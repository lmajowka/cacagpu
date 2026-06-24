# Melhoria de throughput do kernel de busca GPU

**Data:** 2026-06-23
**Status:** Aprovado para implementação

## Contexto e restrições

A ferramenta busca chaves privadas dos Bitcoin Puzzles (1–160) varrendo um range
conhecido até bater no `hash160` alvo. Só temos o `hash160` (não a chave pública),
então **não há atalho algorítmico**: kangaroo/BSGS exigem o ponto público;
simetria/endomorfismo produzem chaves fora do range do puzzle (inúteis aqui). A
busca é força bruta incremental — uma loteria cuja probabilidade de sucesso é
`(chaves testadas) / (tamanho do range)`. Logo, **throughput multiplica a chance
linearmente** e é onde está o ganho real.

Baseline atual: ~80 Mkeys/s numa RTX 3050. Custo dominante por passo: a inversão
modular (`fe_inv` por Fermat) amortizada em `LANES_PER_THREAD=16` lanes via
Montgomery batch inversion.

## Objetivo

Aumentar Mkeys/s sem mudar a estratégia de busca (lanes com start aleatório
andando `+G`). Meta estimada: ~1.5–2x combinando inversão otimizada + redesign
afim; ganho incremental adicional via tuning.

## Escopo

Fora de escopo: checkpoint/resume, mudança de estratégia de cobertura, suporte a
chave pública. Apenas throughput do kernel existente.

## Mudança 1 (combinada A+B): inversão addition-chain + redesign afim

Implementadas juntas, numa única alteração ao kernel, testadas em conjunto.

### A — Inversão por addition-chain

Substituir `fe_inv` (square-and-multiply sobre `p−2`, ~256 quadrados + ~250
multiplicações porque `p−2 = 0xFFFFFFFEFFFFFC2D` é quase todo bits 1) pela cadeia
de adição canônica do libsecp256k1 (Bitcoin Core `secp256k1_fe_inv`):

```
x2   = x^(2^2  − 1)
x3   = x^(2^3  − 1)
x6   = x^(2^6  − 1)
x9   = x^(2^9  − 1)
x11  = x^(2^11 − 1)
x22  = x^(2^22 − 1)
x44  = x^(2^44 − 1)
x88  = x^(2^88 − 1)
x176 = x^(2^176 − 1)
x220 = x^(2^220 − 1)
x223 = x^(2^223 − 1)
// combinação final com os deslocamentos restantes de p−2
→ ~255 quadrados + ~15 multiplicações
```

Como a inversão é o custo dominante (mesmo amortizada), trocar ~250 mults por
~15 é o maior ganho isolado.

### B — Redesign para coordenadas afins

Hoje cada passo do `k_step` faz **soma Jacobiana** (`point_add_affine`, ~11 mults)
**e depois uma inversão separada** (`fe_inv` em `Z`) só para extrair o afim e
hashear. São dois custos.

No design afim, as lanes passam a ser armazenadas como ponto **afim `(x, y)`**, e
a **batch-inversion única** por thread/passo inverte `(xⱼ − x_G)` — que serve
simultaneamente para somar `+G` *e* já produz as coordenadas afins do ponto novo
para hashear:

```
inv = 1 / (xⱼ − x_G)            // batch (Montgomery) inversion entre as lanes
λ   = (yⱼ − y_G) · inv
x₃  = λ² − x_G − xⱼ
y₃  = λ · (xⱼ − x₃) − yⱼ
```

Semântica idêntica à atual: no passo `s` a lane representa a chave
`seed + step_base + s`; hasheia-se o ponto atual e depois avança `+G`. A chave
recuperada em caso de match continua `seed[lane] + step_base + s`.

Ganhos: elimina a soma Jacobiana (~11 mults) e a `affine_from_jacobian` (~4
mults), substituindo por ~3 mults afins; uma só inversão por passo serve soma e
hash. Memória cai de 96 bytes/lane (X,Y,Z) para 64 bytes/lane (x,y).

### Caso de borda: denominador zero (`xⱼ == x_G`)

Só ocorre se a chave da lane ≡ 1 ou ≡ n−1 (ponto = ±G). Astronomicamente
impossível dentro dos ranges 2^70+ dos puzzles abertos. Mantém-se um guard
análogo ao tratamento atual de `Z == 0` na batch inversion (lane com denom 0 é
pulada na composição do produto acumulado), para nunca gerar lixo de
divisão-por-zero. Não se implementa o doubling correto desse caso por ser
inalcançável na prática.

### Seeding

`k_seed` continua fazendo o `scalar_mul_base(seed)` inicial, mas agora converte o
resultado para afim uma única vez (uma inversão por lane no init, custo
desprezível) e armazena `(x, y)` em vez de Jacobiano.

### Verificação da Mudança 1

- `make test` com `CGO_ENABLED=1 ... -count=1` (o cache do `go test` não rastreia
  a lib cgo estática; após recompilar o kernel é obrigatório forçar re-run).
- `TestGPUHash160MatchesReference`: garante que o pipeline campo/curva/hash da GPU
  produz `hash160` byte-idêntico à referência CPU `privateKeyToHash160` em chaves
  fixas + aleatórias. Um inverso errado (cadeia mal transcrita) ou uma soma afim
  errada → x errado → hash diferente → teste falha. É a rede de segurança das duas
  mudanças de matemática.
- `TestGPUSearchFindsKey`: roda o kernel completo contra uma chave conhecida,
  validando a recuperação da chave em afim.
- Medir Mkeys/s com um run curto antes/depois para confirmar o ganho real no
  hardware.

## Mudança 2 (C): tuning de lanes/ocupação

Somente após a Mudança 1 estar correta e medida. Com a estrutura afim (menos
memória/lane), varrer empiricamente:

- `LANES_PER_THREAD` (16 → 32 / 48): mais lanes amortizam mais a inversão, mas
  `prefix[]` e `zinv[]` crescem e podem causar spill de local memory.
- `THREADS_PER_BLOCK`: ocupação do SM.

Para cada combinação, medir Mkeys/s num run curto e manter a melhor. Documentar o
resultado. Possíveis ajustes adicionais: `__restrict__` nos ponteiros de device,
padrões de acesso à memória.

### Verificação da Mudança 2

`make test -count=1` (tuning não deve alterar resultados, só desempenho) +
medição de Mkeys/s por configuração.

## Arquivos afetados

- `gpu/secp256k1_gpu.cu` — `fe_inv` (cadeia), `k_seed` (armazena afim), `k_step`
  (loop afim + batch inversion de `xⱼ − x_G`), struct de lane afim,
  `LANES_PER_THREAD`/`THREADS_PER_BLOCK` (estágio C).
- `gpu/secp256k1_gpu.h` — se a representação de ponto exposta mudar (provavelmente
  interno ao `.cu`, sem mudança de interface `extern "C"`).
- `search.go` / `gpu.go` — provavelmente inalterados (interface
  init/run/free e layout de seeds em big-endian permanecem).

## Riscos

- **Transcrição da cadeia de inversão:** mitigado pela cadeia consagrada do
  Bitcoin Core + teste de hash160.
- **Erro na álgebra afim:** mitigado pelo mesmo teste (qualquer desvio muda o
  hash).
- **Spill de registradores ao subir `LANES_PER_THREAD`:** isolado no estágio C,
  decidido por medição.
