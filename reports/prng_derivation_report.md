# Auditoria Estrutural de PRNG, Sementes e Derivação — Bitcoin Puzzle

## 1. Ataque Algébrico a LCG (Determinantes de Hankel 2×2, #33–#70)
- GCD global dos determinantes de Hankel ($d_n d_{n+2} - d_{n+1}^2$): `1`
- Zeros mod $2^{31}$ nos bits baixos: `0` | Módulos clássicos (`glibc`, `Park-Miller`, `Java 2^48`): `{'2^31-1_park_miller': 0, '2^31_glibc': 0, '2^32': 0, '2^48_java': 0}`
- **LCG detectado:** `False`

## 2. Linearidade em $\mathbb{F}_2$ (LFSR / Xorshift / Mersenne Twister)
- Berlekamp–Massey por plano de bit (16 planos, len 53, esperado `26.5`): média = **26.69**, mín = **24**
- Berlekamp–Massey fluxo contínuo (512 bits livres, esperado `256`): **257**
- Posto de matriz binária $32 \times 32$ em $\mathbb{F}_2$ (#39–#70): **31 / 32**
- **Anomalia linear $\mathbb{F}_2$:** `False`

## 3. Encadeamento de Hash ($k_{n+1} = \text{mask}(H(\text{estado}_n))$) & Seeds Triviais 2015
- Recorrências diretas (`SHA256`, `SHA256d`, `SHA512`, `MD5` sobre privkey/pubkey/endereço/x-coord): `0` acertos
- Seeds triviais 2015 (`HMAC-SHA512`/`SHA256` em 6 formatos de índice): `0` acertos

## 4. Quantização IEEE-754 (`double` 53-bit) & Frações Contínuas (`rand()` 31-bit, calibrado Dirichlet)
- Chaves $n \ge 60$ com $\ge 6$ zeros extras de mantissa `float64`: `0 / 23` (média de trailing zeros = `1.304`, esperado `1.0`)
- Denominadores fixos `rand()` (`32767`, `2^31-1`, `2^32-1`) em $n \ge 40$: `{'msvc_rand_32767': 0, 'posix_rand_2^31-1': 0, 'u32_2^32-1': 0}`
- Frações contínuas $q < 2^{31}$ em $n \ge 70$ (acima do limite de Dirichlet $2^{-62}$): `0 / 13`
- **Quantização float/rand detectada:** `False`

## 5. Reuso de Fluxo / Substrings Deslizantes (janelas de 24 bits em 82 chaves)
- Janelas escaneadas: **2023** | Colisões aleatórias esperadas: `0.122` | Observadas: **0**
- **Reuso de stream detectado:** `False`

## 6. Entropia de Shannon & Informação Mútua Não-Linear (Nibbles)
- Entropia de Shannon (878 nibbles livres, máx `4.0000`): **3.9878 bits** ($\chi^2 = 14.683$, $p = 0.4745$)
- Informação mútua entre chaves vizinhas ($I(k_n; k_{n+1})$ LSB nibble): **2.0076 bits** (nulo permutado = `1.9225`, $p = 0.1437$)

## 7. Veredito Estrutural
- **Todas as 6 famílias de geradores fracos (LCG, LFSR/Xorshift/MT, encadeamento direto de hash/pubkey, quantização float64/rand31, reuso de janela de bitstream e dependência não-linear MI) foram matematicamente refutadas sem força bruta.**
- O comportamento bate integralmente com o relato do criador (derivação CSPRNG/BIP32/HMAC-SHA512 mascarada por bits).
