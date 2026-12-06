<div align="center">

# BTCPuzzle — Cryptanalysis Lab & Zero-`nvcc` CUDA PTX (`sm_89`) Engines

**SOTA secp256k1 Pollard's Kangaroo (`2.16 Gops/s`) • Puzzle #71 P2PKH Engine (`2.32 Gkeys/s`) • C++17 BKZ-20 • PARI/GP & Gröbner/Coppersmith Research**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20%7C%20Apache--2.0-blue.svg)](#licença)
[![Rust 2024](https://img.shields.io/badge/rust-2024%20edition-orange.svg)](kangaroo_rs/Cargo.toml)
[![CUDA PTX sm_89](https://img.shields.io/badge/CUDA%20PTX-sm__89%20%7C%200%20spills-76b900.svg)](kangaroo_rs/src/p71_ptx.rs)
[![C++17 BKZ-20](https://img.shields.io/badge/C%2B%2B17-BKZ--20%20%CE%B4%E2%82%80%E2%89%881.012-00599C.svg)](tools/lattice/main.cpp)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B%20%7C%20uv-3776AB.svg)](pyproject.toml)

</div>

---

Laboratório completo de engenharia GPU de baixo nível e criptoanálise matemática sobre o **Bitcoin Puzzle Challenge (#1–#160)**, reunindo no mesmo repositório:

- **Motor Pollard's Kangaroo SOTA em Rust + PTX `sm_89` (zero `nvcc` / zero MSVC):** **`2.16 Gops/s`** na RTX 4070 (`15.85×` vs WGSL), resolvendo o **Puzzle #70** de forma cega (só pela PubKey) em **`33.42 s`**.
- **Motor Puzzle #71 (`EC + SHA-256 + RIPEMD-160`) em PTX `sm_89`:** **`2.32 Gkeys/s`** pico (**`2.27 Gkeys/s`** sustentado end-to-end, **0 spills**), resolvendo **Puzzle #32** cegamente só pelo endereço Base58 em **`0.286 s`**, com **Multi-Target Proof-of-Work (1–16 endereços simultâneos)**.
- **Cliente HTTP Async de Pool + Ledger Local Bayesiano:** suporte plugável a `btcpuzzle_info`, `generic_rest` e `local_ledger`, garantindo que a chave privada real **nunca** saia da máquina.
- **Motor C++17 `BKZ-20` nativo para Windows** (`BigInt` + `FloatMP 640-bit` + enumeração exata Schnorr–Euchner + prova formal unimodular, $\delta_0 \approx 1.012$ em $d=82$).
- **10 auditorias criptanalíticas reproduzíveis** sobre as 82 chaves resolvidas e os 5 alvos expostos não resolvidos (**#140, #145, #150, #155, #160**) usando **PARI/GP 2.19**, **`gmpy2`**, **`sympy`**, **`galois`** e **`bkz_engine`**.

---

## Arquitetura do Projeto

```mermaid
flowchart LR
    subgraph GPU["Rust + Zero-nvcc CUDA PTX (sm_89)"]
        PTX1["ptx_gen.rs — Kangaroo SOTA (2.16 Gops/s, SafeGCD 12x62)"]
        PTX2["p71_ptx.rs — EC + SHA256 + RIPEMD160 (2.32 Gkeys/s, 1..16 PoW)"]
        DRV["nvcuda.dll FFI (libloading, zero nvcc)"]
        PTX1 --> DRV
        PTX2 --> DRV
    end

    subgraph POOL["Pool e Coordenacao (Python Async)"]
        CLI["pool/pool_client.py (btcpuzzle_info | generic_rest | local_ledger)"]
        LEDGER["data/scanned_ranges_p71.json (Exclusao Bayesiana)"]
        CLI -->|"p71-range JSON"| DRV
        CLI <--> LEDGER
    end

    subgraph CRYPTO["Stack Algebrico e Criptoanalise"]
        PARI["PARI/GP 2.19.1 (Semaev S3/S4, Xedni, Isogenias)"]
        BKZ["C++17 bkz_engine (LLL / DeepLLL / BKZ-20 d=82)"]
        PY["Python (gmpy2 + sympy + galois — Coppersmith, Grobner, GLV)"]
        PARI --> REP["reports/*.md + *.json (10 relatorios verificados)"]
        BKZ --> REP
        PY --> REP
    end
```

---

## Benchmarks Reais (NVIDIA GeForce RTX 4070 — `sm_89`)

### 1. Comparativo de Throughput

| Engine | Operação por passo | Backend | Spills / Regs | Throughput (RTX 4070) | Speedup |
|:---|:---|:---|:---|---:|---:|
| `kangaroo_cpu` | EC Add (Montgomery batch) | Rust `rayon` (12 threads) | — | `38.99 Mops/s` | `1.0×` |
| `kangaroo_gpu` | EC Add (32-bit emulado) | `wgpu` WGSL (DX12) | — | `136.13 Mops/s` | `3.5×` |
| **`kangaroo_cuda`** | **EC Add SOTA (`P ~ -P`, anti-4-ciclo)** | **PTX `sm_89` SafeGCD 12×62** | **0 B / 114 r** | **`2,157.71 Mops/s` (`2.16 Gops/s`)** | **`55.3×` (`15.85×` vs WGSL)** |
| **`p71_cuda`** | **EC Add + SHA-256 + RIPEMD-160 + Bloom** | **PTX `sm_89` `C ± i·G` SafeGCD** | **0 B / 178 r** | **`2,321.21 Mkeys/s` (`2.32 Gkeys/s`)** | **`~2.8×` vs BitCrack** |

### 2. Resoluções Cegas Validadas (Zero Vazamento da Chave Privada)

| Puzzle | Modo / Entrada | Chave Recuperada (`hex`) | Tempo | Velocidade Efetiva | Detalhes |
|---:|:---|:---|---:|---:|:---|
| **#24** | `p71-solve` (**só endereço Base58**) | `dc2a04` | `0.005 s` | `1.22 Gkeys/s` | Multi-target PoW 4/4 em `5 ms` (`1.77 Gkeys/s`) |
| **#32** | `p71-solve` (**só endereço Base58**) | `b862a62e` | `0.286 s` | `2.05 Gkeys/s` | WIF `KwDi…MYTd` exato |
| **#56** | `solve cuda sota` (só PubKey) | `9d18b63ac4ffdf` | `0.138 s` | `1.18 Gops/s` | $c = 0.86$ (`dp=10`) |
| **#60** | `solve cuda sota` (só PubKey) | `fc07a1825367bbe` | `1.430 s` | `1.56 Gops/s` | $c = 2.93$ (`dp=11`) |
| **#64** | `solve cuda sota` (só PubKey) | `f7051f27b09112d4` | `1.589 s` | `1.87 Gops/s` | $c = 0.98$ (`dp=12`) |
| **#65** | `solve cuda sota` (só PubKey) | `1a838b13505b26867` | `3.360 s` | `1.84 Gops/s` | $c = 1.44$ (`dp=12`) |
| **#70** | `solve cuda sota` (só PubKey) | `349b84b6431a6c4ef1` | **`33.424 s`** | **`1.97 Gops/s`** | $c = 2.70$, `3.99M` DPs (`dp=14`) |
| **#71** | `p71-scan` / `local_ledger` (ao vivo) | *(não resolvido)* | `10.03 s` | **`2.27 Gkeys/s`** | `22.76B` chaves reais/10s; $2^{45}$ em ~`4.3 h` |

### 3. Engenharia PTX Ada Lovelace (`sm_89`)
- **Zero `nvcc` e zero Visual Studio (`cl.exe`):** todo o PTX é gerado deterministicamente em Rust (`src/ptx_gen.rs` e `src/p71_ptx.rs`) com inlining 100% (eliminando chamadas `CALL.REL.NOINC` e shuffles ABI) e carregado via JIT diretamente na `nvcuda.dll`.
- **Bernstein–Yang SafeGCD 12×62:** substitui inversão de Fermat $a^{p-2}$ (~270 ops) por 12 blocos de 62 `divsteps` (~11.6× menos multiplicações), mantendo os prefixos de Montgomery residentes na **L2 de 36 MB** da RTX 4070.
- **Simetria dual-key `C ± i·G` no Motor `#71`:** centro `C` fica 100% em registradores, tabela `[STRIDE_G, 1·G..128·G]` em `__shared__` (`8.5 KB`), gerando **257 chaves contíguas válidas em `[2⁷⁰, 2⁷¹)` por 1 única inversão SafeGCD**.
- **SHA-256 (33 B) + RIPEMD-160 (32 B) especializados:** `shf.r.wrap.b32`, `prmt.b32`, `lop3.b32`, poda em tempo de compilação de 50% das palavras zero/constantes, **early-reject em `h0`** pulando as últimas 3 rodadas em 99.99999998% das chaves e **filtro de Bloom 64-bit em registradores (2 estágios)** para até 16 endereços de Proof-of-Work simultâneos com **0 spills**.
- **Anti-2/4-ciclo no Kangaroo SOTA:** histórico `(last_j, last2_j)` empacotado nos bits `16..31` de `meta` elimina ciclos abelianos de tamanho 2 e 4 sob classe de equivalência $P \sim -P$, viabilizando a resolução estável do **#70**.

---

## Pesquisa Criptanalítica & Algébrica (10 Relatórios Verificados)

Todas as 160 entradas do desafio foram verificadas criptograficamente (`secp256k1` + SHA-256 + RIPEMD-160 + Base58Check). Os testes algébricos provaram que o padrão 5-em-5 (`#75, #80, …, #160`) advém exclusivamente da exposição deliberada das PubKeys on-chain e quantificaram a barreira matemática exata de cada família de ataque nos alvos não resolvidos **`#140–#160`**:

| Auditoria | Motor / Escopo | Resultado Principal | Relatório |
|:---|:---|:---|:---|
| **Estatística + LLL 300-bit** | Python `Decimal` LLL + MC null (82 chaves) | Uniformidade KS $p=0.6834$; 5-em-5 vs contíguo $p=0.5618$; LLL #75–#130 $p_{\text{emp}}=0.952$ | [cryptanalysis_report.md](reports/cryptanalysis_report.md) |
| **PRNG / Seed / Derivação** | LCG Hankel, BM $\mathbb{F}_2$, hashes, float64/CF | GCD Hankel=1; 0 recorrências/seeds; 0 colisões 24-bit; entropia nibble `3.9878/4.0` bits | [prng_derivation_report.md](reports/prng_derivation_report.md) |
| **BKZ-20 Alta Dimensão (`d=40..82`)** | C++17 `bkz_engine.exe` (`FloatMP 640b`, unimodular) | $\delta_0 \approx 1.012$ em $d=82$ (-39.9% vs LLL); HNP/relações lineares $p \in [0.188, 0.923]$ | [bkz_lattice_report.md](reports/bkz_lattice_report.md) |
| **PARI/GP `secp256k1` & Twist** | `PARI/GP 2.19.1` (82 chaves + 88 PubKeys) | $p\pm1, n\pm1$, twist fatorados; `ord_n(p)=(n-1)/6` (254b); twist `109.6b`; min `Z_n^*` `247b` | [pari_algebraic_report.md](reports/pari_algebraic_report.md) |
| **Corpos Finitos & Divisão** | `gmpy2 2.3` + `sympy 1.14` + `galois 0.4` | BM $\mathbb{F}_2$ (`1815/1816.5`) e $\mathbb{F}_{2^8}$ (`206/205.5`); $\psi_2\text{–}\psi_4$ 9/9; posto 48×48=`48/48` | [galois_algebraic_report.md](reports/galois_algebraic_report.md) |
| **Simetria GLV & Multi-Target** | Gauss–Lagrange 2D + simulação Kangaroo | `2-fold` $1.52\times$; `6-fold` escapa 100% em intervalo 1D (cruza só em `254b`); $M=16$ dá $3.48\times$ | [glv_symmetry_report.md](reports/glv_symmetry_report.md) |
| **Semaev $S_3/S_4$ + Gröbner (`#140–#160`)** | PARI/GP + SymPy `grevlex` + solver IC real | $S_4$ `191/191` monômios; IC puro resolve 14–20b (`22–827 ms`); `99k` raízes `#140–#160` $p=0.59$; F4/F5 $2^{605}$ | [semaev_groebner_140_160.md](reports/semaev_groebner_140_160.md) |
| **Coppersmith-BKZ + BSGS (`#140–#160`)** | C++17 `BKZ-20` + `gmpy2` BSGS (`688M` offsets) | Raiz plantada recuperada em $p_{256}$ (`167 ms`); barreira $\alpha_{\max}=0.113$ (Newton $1/6$ vs $0.50$); **38/38** resultantes=0; BSGS=0 | [coppersmith_bkz_140_160.md](reports/coppersmith_bkz_140_160.md) |
| **Xedni, Isogenias & Cheon (`#140–#160`)** | PARI/GP lifts $\tilde{E}/\mathbb{Q}$ + `polmodular` | Lifts reais `#140–#160` explodem $\Delta$ para `3056–4980b`; isogenias $\ell\le13$ preservam `#E'=n`; Cheon $2^{87.7}$; `2.83M` relações=0 | [xedni_group_attack_140_160.md](reports/xedni_group_attack_140_160.md) |
| **Resumo Consolidado** | Benchmark RTX 4070 + extrapolações + síntese | Tabela consolidada até `#160` + validação 6/6 (`stack_verification.json`) | [research_summary.md](reports/research_summary.md) |

---

## Como Executar (Quickstart)

### Pré-requisitos
- **GPU NVIDIA** (Ada Lovelace `sm_89` / RTX 40xx; requer apenas o driver NVIDIA com `nvcuda.dll`, sem `nvcc`).
- **Rust** (`cargo` 1.85+ / edition 2024) e **Python 3.11+** gerenciado via **`uv`**.
- **Opcional (auditorias algébricas):** `PARI/GP` (`tools/pari/gp64.exe`) e `g++` MinGW64/GCC com `-lquadmath -fopenmp` para compilar `tools/lattice/bkz_engine.exe`.

### 1. Configurar ambiente Python & validar stack
```powershell
Copy-Item .env.example .env
uv sync
uv run python -m analysis.fetch_dataset
uv run python -m analysis.verify_algebra_stack
```

### 2. Compilar e testar motores Rust + CUDA PTX (11 testes bit-a-bit)
```powershell
Set-Location kangaroo_rs
cargo test --release

# Benchmarks de pico na sua GPU:
.\target\release\kangaroo_rs.exe benchmark     # Kangaroo CPU vs WGSL vs PTX (resolve até #70)
.\target\release\kangaroo_rs.exe ptx-tune      # Sweep L2-resident SafeGCD Kangaroo
.\target\release\kangaroo_rs.exe p71-tune      # Sweep Gkeys/s do motor #71 (EC+SHA256+RIPEMD160)

# Provas cegas individuais:
.\target\release\kangaroo_rs.exe solve 70 cuda sota   # Puzzle #70 só pela PubKey (~33s na 4070)
.\target\release\kangaroo_rs.exe p71-solve 32         # Puzzle #32 só pelo endereço Base58 (~0.28s)
.\target\release\kangaroo_rs.exe p71-scan 10          # Scan aleatório de 10s no #71 (0 = contínuo)
```

### 3. Cliente HTTP de Pool & Ledger Local Bayesiano (`#71`)
```powershell
# Teste E2E offline (mock HTTP pool + RTX 4070 PTX multi-target PoW + prova de zero vazamento):
uv run python -m pool.mock_pool_server

# Ledger local Bayesiano (nunca repete sub-ranges; salva progresso em data/scanned_ranges_p71.json):
uv run python -m pool.pool_client --provider local_ledger --chunk-bits 34 --max-ranges 0

# Conectar a pool HTTP compatível (configure POOL_USER_TOKEN e POOL_API_BASE_URL no .env):
uv run python -m pool.pool_client --provider btcpuzzle_info --max-ranges 0
```

### 4. Recompilar o motor C++17 `BKZ-20` & rodar auditorias algébricas
```powershell
# Compilar bkz_engine.exe (GCC / WinLibs MinGW64):
g++ -O3 -march=native -std=c++17 -fopenmp -static tools\lattice\main.cpp -lquadmath -o tools\lattice\bkz_engine.exe

# Executar auditorias:
uv run python -m analysis.run_audit
uv run python -m analysis.prng_derivation_audit
uv run python -m analysis.bkz_lattice_audit
uv run python -m analysis.pari_algebraic_audit
uv run python -m analysis.finite_field_galois_audit
uv run python -m analysis.glv_symmetry_analysis
uv run python -m analysis.semaev_groebner_140_160
uv run python -m analysis.coppersmith_bkz_140_160
uv run python -m analysis.xedni_group_attack_140_160
uv run python -m analysis.summarize_benchmark
```

---

> [!CAUTION]
> **Segurança Crítica em Caso de Descoberta (Puzzle #71 / #72+):**
> - **Nunca** transmita uma transação padrão para o mempool público: assim que sua PubKey aparecer no mempool, bots executando Pollard's Kangaroo podem recuperar a chave privada em minutos e substituir a transação via RBF (como ocorreu no Puzzle #69).
> - Crie e assine a transação offline (ex.: Electrum) e envie a transação assinada **diretamente a um minerador via MARA Slipstream**.
> - No `pool/pool_client.py`, somente chaves de **Proof-of-Work** são enviadas ao coordenador HTTP; qualquer chave privada do endereço alvo real é salva **estritamente em disco local** (`reports/p71_found_key.txt`, ignorado no `.gitignore`).

---

## Estrutura do Repositório

```text
BTCPuzzle/
├── kangaroo_rs/                 # Motores Rust + WGSL + CUDA PTX (sm_89, zero nvcc)
│   └── src/
│       ├── ptx_gen.rs           # Gerador PTX SafeGCD 12x62 Kangaroo (2.16 Gops/s)
│       ├── p71_ptx.rs           # Gerador PTX EC + SHA-256 + RIPEMD-160 + Bloom (2.32 Gkeys/s)
│       ├── kangaroo_cuda.rs     # Loader nvcuda.dll + motor Kangaroo SOTA
│       ├── p71_cuda.rs          # Motor multi-target PoW & scanner #71
│       ├── hash160.rs           # SHA-256, RIPEMD-160, Base58Check, WIF em Rust puro
│       └── field.rs / point.rs  # Aritmética secp256k1 exata (CPU referência + testes)
├── pool/                        # Cliente HTTP async de pool & teste E2E
│   ├── pool_client.py           # Adapters: btcpuzzle_info | generic_rest | local_ledger
│   └── mock_pool_server.py      # Validação E2E (GPU real + invariante anti-vazamento)
├── tools/
│   ├── lattice/                 # Motor C++17 BigInt + FloatMP 640b LLL/DeepLLL/BKZ-20
│   └── pari/                    # Binário local PARI/GP (ignorado no git)
├── analysis/                    # 14 módulos de verificação e criptoanálise algébrica
│   └── pari_scripts/            # Scripts GP nativos (secp256k1, Semaev S4, Xedni lifts)
├── reports/                     # 10 relatórios verificados (.md + .json)
├── .agents/skills/              # Skill Antigravity empacotada (ecdlp-cryptanalysis)
├── .env.example                 # Modelo de configuração (sem credenciais)
├── LICENSE-MIT                  # Licença MIT
└── LICENSE-APACHE               # Licença Apache-2.0
```

## Licença

Este projeto possui licença dupla sob **MIT** ([LICENSE-MIT](LICENSE-MIT)) ou **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), à sua escolha.
