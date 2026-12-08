# Auditoria Criptanalítica e Estatística — Bitcoin Puzzle Challenge

## 1. Integridade Criptográfica do Dataset
- **Puzzles totais:** 160
- **Chaves privadas verificadas (secp256k1 + Hash160 + Base58Check):** 82 (#1–#70 e 5 em 5 de #75 a #130)
- **Chaves públicas verificadas na curva:** 88 (inclui #135 resolvida sem privkey pública e #140–#160 não resolvidas)
- **Regra exata de exposição acima de #70 (`bits >= 75` e `bits % 5 == 0`):** `True` (`[75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160]`)

## 2. Testes de Uniformidade na Posição Normalizada $u_n = (k_n - 2^{n-1}) / 2^{n-1}$
- Amostra ($n \ge 8$): **75** chaves
- Média observada: **0.5179** (esperado: `0.5000`) | Variância: **0.0708** (esperado: `0.0833`)
- Kolmogorov–Smirnov: $D = 0.0806$, **$p = 0.6834$**
- Cramér–von Mises: $T = 0.1169$, **$p = 0.5093$**
- Qui-quadrado (decis): $\chi^2 = 9.93$, **$p = 0.3559$** | Contagem: `[5, 6, 7, 9, 10, 4, 14, 7, 6, 7]`
- Qui-quadrado (quartis): $\chi^2 = 2.60$, **$p = 0.4575$** | Contagem: `[14, 23, 21, 17]`

## 3. Comparação Estatística: Coorte 5 em 5 (#75–#130) vs Contígua (#8–#70)
- Contígua ($n=63$): média = **0.5280**
- Padrão 5 em 5 ($n=12$): média = **0.4648**
- KS 2-amostras: $D = 0.2341$, **$p = 0.5618$**
- Mann–Whitney U: $U = 431.0$, **$p = 0.4480$**
- **Conclusão:** Coorte 5 em 5 é estatisticamente indistinguível (`distinguishable = False`).

## 4. Dependência Sequencial e Espectral (#8–#70)
- Maior $|r_k|$ (lags 1–10): **0.2053** (limite Bartlett 95%: `±0.2469`)
- Ljung–Box (10 lags): $Q = 6.88$, **$p = 0.7367$**
- Runs test (mediana 0.5): observadas = **33** (esperadas = `32.4`), $z = 0.15$, **$p = 0.8843$**
- Espectro DFT (Fisher $g$): $g = 0.1480$, $p_{\text{upper}} = 0.2538$

## 5. Auditoria em Nível de Bit (excluindo MSB forçado = 1)
- Total de bits livres analisados: **3633**
- Fração de `1`s (monobit): **0.49216** ($p = 0.3528$)
- Taxa de transições adjacentes (`0↔1`): **0.49859** ($p = 0.8800$)
- Peso de Hamming agregado: $\chi^2 = 62.30$ ($df=74$), **$p = 0.8320$**
- Viés por posição de bit (janela 24 bits, limiar Bonferroni `0.00208`): min $p$ MSB = **0.0021** (offset `-9`, `23/73` uns, `sig=False`), min $p$ LSB = **0.0712** (bit `2`, `48/79` uns, `sig=False`)
- Sobreposição entre chaves vizinhas ($k_n$ vs $k_{n+1}$): alinhado LSB = **0.4923** ($p = 0.4699$); shift-1 (`k_{n+1}>>1`) = **0.5107** ($p = 0.3117$)

## 6. Criptoanálise Algébrica & Redução de Reticulados (LLL Exato)
- **Relações lineares curtas (#59–#70, dim 12):** norma mínima / heurística Gaussiana = **1.229** (`anômalo = False`)
- **Relações lineares calibradas (#75–#130 alinhados a 130 bits, dim 12):** norma mínima / média Monte Carlo nula = **1.099** ($p_{\text{emp}} = 0.952$, `anômalo = False`)
- **GCDs adjacentes > 100:** `[{'pair': [51, 52], 'gcd': 212}]`
- **SHA-256 ingênuo do índice:** `0` correspondências

## 7. Custo Real de Quebra — RTX 4070 (Kangaroo 2.2 Gops/s vs P2PKH 0.6 Gkeys/s)
- Multiplicador por passo de +5 bits no Kangaroo: **$\sqrt{2^5} = 5.657\times$**

| Bits | Status | PubKey Exposta | $\log_2(\text{BF})$ | $\log_2(\text{Kangaroo})$ | RTX 4070 Kangaroo | RTX 4070 Força Bruta |
|---:|:---:|:---:|---:|---:|---:|---:|
| #30 | Solved | Sim | 28 | 14.94 | 0.01 ms | 447.39 ms |
| #40 | Solved | Sim | 38 | 19.94 | 0.46 ms | 7.64 min |
| #50 | Solved | Sim | 48 | 24.94 | 14.67 ms | 5.4 d |
| #65 | Solved | Sim | 63 | 32.44 | 2.66 s | 487.1 y |
| #70 | Solved | Sim | 68 | 34.94 | 15.02 s | 15,587.8 y |
| #71 | Unsolved | Não | 69 | 35.44 | N/A (PubKey oculta) | 31,175.6 y |
| #75 | Solved | Sim | 73 | 37.44 | 1.42 min | 498,809.2 y |
| #80 | Solved | Sim | 78 | 39.94 | 8.01 min | 1.60e+07 y |
| #90 | Solved | Sim | 88 | 44.94 | 4.27 h | 1.63e+10 y |
| #100 | Solved | Sim | 98 | 49.94 | 5.7 d | 1.67e+13 y |
| #110 | Solved | Sim | 108 | 54.94 | 182.3 d | 1.71e+16 y |
| #120 | Solved | Sim | 118 | 59.94 | 16.0 y | 1.76e+19 y |
| #130 | Solved | Sim | 128 | 64.94 | 511.0 y | 1.80e+22 y |
| #135 | Solved | Sim | 133 | 67.44 | 2,890.8 y | 5.75e+23 y |
| #140 | Unsolved | Sim | 138 | 69.94 | 16,353.0 y | 1.84e+25 y |
| #145 | Unsolved | Sim | 143 | 72.44 | 92,506.4 y | 5.89e+26 y |
| #150 | Unsolved | Sim | 148 | 74.94 | 523,295.4 y | 1.88e+28 y |
| #160 | Unsolved | Sim | 158 | 79.94 | 1.67e+07 y | 1.93e+31 y |

## 8. Veredito Técnico
- **Nenhum viés estatístico, correlação de bits, máscara compartilhada ou relação linear/modular (LLL calibrado) foi encontrado** nas 82 chaves resolvidas.
- Os dados são 100% compatíveis com derivação via CSPRNG/HMAC-SHA512 (ex.: BIP32 mascarado ao intervalo $[2^{n-1}, 2^n - 1]$).
- O padrão de 5 em 5 é **puramente consequência da exposição intencional da chave pública on-chain** pelo criador, reduzindo o problema de hash P2PKH $O(2^{n-1})$ para ECDLP limitado $O(2^{(n-1)/2})$ via **Pollard's Kangaroo**.
