# Detecção de Anomalias em Imagens com Autoencoders Convolucionais (WTA-AE)

Projeto e estudo experimental sobre detecção e localização não supervisionada de anomalias industriais operando **exclusivamente sobre pixels brutos em alta resolução nativa** (até $1024 \times 1024$ pixels) nas 15 categorias do conjunto **MVTec AD**, utilizando ***Winner-Take-All Autoencoders* (WTA-AE)** treinados do zero em PyTorch — sem dependência de *backbones* pré-treinados em bases externas. O relatório completo detalhando toda a pesquisa está disnponível em `auto-anomaly.pdf` na raiz do repositório.

### Destaques Quantitativos (MVTec AD, 15 categorias, sem pesos pré-treinados)

| Marco Experimental | Configuração Principal | Resultado Alcançado |
| :--- | :--- | :--- |
| **Melhor localização global (AU-PRO / PxROC)** | WTA-AE $S=6$, $w=2$, $k_L=0{,}50$, $\alpha_{\text{eval}}=0{,}80$ | **0,8333** AU-PRO \| **0,8429** ObjPRO \| **0,9337** Pixel AUROC |
| **Melhor precisão de segmentação (PxAP / PxF1)** | WTA-AE $S=6$, $w=2$, $k_L=0{,}40$, $\tau_{\text{tex}}=2{,}0$ | **0,4887** Pixel AP \| **0,4855** Pixel F1-máximo \| 0,8301 AU-PRO |
| **Melhor classificação de imagem (ImgROC)** | WTA-AE $S=6$, $w=3$, $k_L=0{,}20$, $\alpha_{\text{eval}}=0{,}80$ | **0,8752** Image AUROC \| **0,9115** Mediana \| 0,8627 ObjImgROC |
| **Maior mediana global (Anti-Vazamento)** | WTA-AE $S=6$, $Z=512$, $k_L=0{,}40$, *Hardtanh*$(0,2)$, `1×1` | **0,8813** Mediana AU-PRO \| 0,8287 Média \| 0,8218 TexPRO |
| **Desempenho operacional (GPU NVIDIA H200)** | WTA-AE $S=6$, 150 épocas em resolução nativa | **129,8–134,1 s/cat** ($\sim 3{,}4\%$ vs. denso $S=6$) \| **101,4–103,1 FPS** |

---

## Sumário

1. [Conjunto de Dados (MVTec AD)](#1-conjunto-de-dados-mvtec-ad)
2. [Arquitetura WTA-AE e Pipeline de Inferência](#2-arquitetura-wta-ae-e-pipeline-de-inferência)
3. [Resultados Quantitativos e Estudos de Ablação](#3-resultados-quantitativos-e-estudos-de-ablação)
4. [Resultados Qualitativos](#4-resultados-qualitativos)
5. [Eficiência Computacional e Fronteiras Práticas](#5-eficiência-computacional-e-fronteiras-práticas)
6. [Estrutura do Repositório e Como Executar](#6-estrutura-do-repositório-e-como-executar)
7. [Referências e Créditos](#7-referências-e-créditos)

---

## 1. Conjunto de Dados (MVTec AD)

Os experimentos cobrem integralmente as **15 categorias** do *benchmark* **MVTec AD** (Bergmann et al., 2019), totalizando **5.354 imagens** (**3.629** normais de treino e **1.725** de teste com máscaras binárias de *ground truth* em nível de pixel).

Para preservar defeitos finos (microfissuras, riscos superficiais e fios rompidos), utiliza-se resolução nativa ajustada apenas ao maior múltiplo de $2^S$ inferior ou igual às dimensões originais ($64$ para a profundidade principal $S=6$):

| Categoria | Tipo | Resolução ($S=6$) | Imagens de Treino | Imagens de Teste |
| :--- | :--- | :---: | :---: | :---: |
| `carpet` | Textura | $1024 \times 1024$ | 280 | 117 |
| `grid` | Textura | $1024 \times 1024$ | 264 | 78 |
| `leather` | Textura | $1024 \times 1024$ | 245 | 124 |
| `tile` | Textura | $832 \times 832$ | 230 | 117 |
| `wood` | Textura | $1024 \times 1024$ | 247 | 79 |
| `bottle` | Objeto | $896 \times 896$ | 209 | 83 |
| `cable` | Objeto | $1024 \times 1024$ | 224 | 150 |
| `capsule` | Objeto | $960 \times 960$ | 219 | 132 |
| `hazelnut` | Objeto | $1024 \times 1024$ | 391 | 110 |
| `metal_nut` | Objeto | $640 \times 640$ | 220 | 115 |
| `pill` | Objeto | $768 \times 768$ | 267 | 167 |
| `screw` | Objeto | $1024 \times 1024$ | 320 | 160 |
| `toothbrush` | Objeto | $1024 \times 1024$ | 60 | 42 |
| `transistor` | Objeto | $1024 \times 1024$ | 213 | 100 |
| `zipper` | Objeto | $1024 \times 1024$ | 240 | 151 |
| **Total** | **5 texturas + 10 objetos** | **Até $1024 \times 1024$** | **3.629** | **1.725** |

---

## 2. Arquitetura WTA-AE e Pipeline de Inferência

![Arquitetura da rede WTA-AE em profundidade S=6](img/architecture.png)

### Componentes Arquiteturais
- **Codificador ($S$ estágios):** sequência de $S$ blocos `Conv2d` ($4 \times 4$, *stride* 2, *padding* 1) + `BatchNorm2d` + `LeakyReLU(0,2)`, dobrando os canais a partir de $C = 32$ até o teto de 512. Em $S=6$, uma entrada $1024 \times 1024 \times 3$ é comprimida para $16 \times 16 \times 512$ ($32 \times 32$ em $S=5$; $8 \times 8$ em $S=7$).
- **Projeção e Gargalo Esparso (WTA):** `Conv2d` $3 \times 3$ + `InstanceNorm2d` projeta para um dicionário *overcomplete* de $Z$ canais ($Z \in \{128, 256, 512\}$), seguido de `ReLU` (formulação padrão) ou `Hardtanh(0, 2)` (variante anti-vazamento). Em seguida, a camada WTA aplica competição espacial ($w \times w$) e de tempo de vida ($k_L$), resultando na densidade teórica de ativações não nulas:
  $$\rho = \frac{k_L}{w^2}$$
- **Ponte `decoder_proj` e Decodificador:** projeta o tensor esparso de volta para 512 canais via convolução $3 \times 3$ (padrão) ou $1 \times 1$ (anti-vazamento, $9\times$ menos parâmetros na ponte) + `BatchNorm2d` + `LeakyReLU`, seguida de $S$ estágios simétricos de `ConvTranspose2d` ($4 \times 4$, *stride* 2) com `Sigmoid` final em $[0, 1]$.

### Treinamento e Pós-Processamento
- **Treinamento:** 150 épocas por categoria, lote $B = 16$, otimizador Adam ($\text{lr}=10^{-3}$, *weight decay* $10^{-5}$, *Cosine Annealing*), precisão mista (AMP com cálculos WTA e de perda em `float32`), perda $\mathcal{L}_1$ com *loss floor* ($0{,}008$ na configuração principal de $S=6$) e corrupção sintética na entrada ($p=0{,}5$) usando a imagem intacta como alvo.
- **Cálculo do Mapa de Anomalias (5 passos):**
  1. **Erro $\mathcal{L}_1$ sensível ao canal dominante:** $E_{\text{bruto}} = 0{,}5 \cdot \text{mean}_c |x_c - \hat{x}_c| + 0{,}5 \cdot \max_c |x_c - \hat{x}_c|$.
  2. **Atenuação de textura (*Texture Damping*):** $E_{\text{tex}} = E_{\text{bruto}} / (1 + \tau_{\text{tex}} \|\nabla x\|)$ com $\tau_{\text{tex}} = 2{,}0$ nas configurações principais de $S=6$.
  3. **Suavização e alinhamento de bordas:** filtro Gaussiano ($\sigma = 8{,}0$) seguido de *Fast Guided Filter* ($r = 8, \varepsilon = 0{,}01$) guiado pela imagem RGB original.
  4. **Calibração normal em Z-score:** estatísticas das imagens normais de treino combinando média/desvio globais e espaciais em grade $64 \times 64$ ($\lambda = 0{,}30$), mapeadas por $\text{Softplus}((E(x) - \mu)/\sigma - 0{,}5)$.
  5. **Pontuação de imagem (*top-k%*):** média dos $0{,}1\%$ pixels de maior intensidade no mapa calibrado.

---

## 3. Resultados Quantitativos e Estudos de Ablação

### 3.1 Comparação Global nas 15 Categorias (`AU-PRO@0,3 / Image AUROC`)

Para isolar o efeito puro do WTA mantendo a mesma profundidade ($S=5$, $32 \times 32$), a referência densa **Sem WTA** ($w=1, k_L=1{,}0$, $51{,}1\%$ de ativações positivas) obtém `0,8189` de AU-PRO (`0,7832` em objetos; `0,8406` Image AUROC). Ativar o mecanismo WTA **na mesma profundidade $S=5$** já eleva o resultado para `0,8267` de AU-PRO / `0,8112` ObjPRO ($Z=256, k_L=0{,}20$), `0,8298` de AU-PRO / `0,8188` ObjPRO ($Z=512, k_L=0{,}10$) e `0,8701` Image AUROC ($Z=256, k_L=0{,}10$).

Combinando a competição WTA com a profundidade ótima **$S=6$**, obtém-se o desempenho detalhado abaixo:

| Categoria | Tipo | Sem WTA ($S=5$, denso) | WTA $S=6$ ($w=2, k_L=0{,}50$) | WTA $S=6$ ($w=3, k_L=0{,}20$) | WTA $S=6$ Anti-Vaz. ($Z=512, k_L=0{,}40$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `carpet` | Textura | **0,6970** / 0,5678 | 0,5812 / 0,6770 | 0,5496 / 0,6838 | 0,5822 / **0,7119** |
| `grid` | Textura | **0,9686** / 0,9983 | 0,9637 / 0,9942 | 0,9560 / **1,0000** | 0,9626 / 0,9916 |
| `leather` | Textura | **0,9511** / **0,9718** | 0,9080 / 0,8821 | 0,9042 / 0,9385 | 0,9155 / 0,9222 |
| `tile` | Textura | **0,9397** / **1,0000** | 0,7495 / 0,9744 | 0,6594 / 0,9026 | 0,7673 / 0,9650 |
| `wood` | Textura | **0,8942** / **0,9772** | 0,8691 / 0,9632 | 0,8251 / 0,9754 | 0,8813 / 0,9763 |
| `bottle` | Objeto | 0,6554 / 0,9651 | 0,7955 / 0,9730 | **0,8085** / **0,9802** | 0,7853 / 0,9786 |
| `cable` | Objeto | 0,5655 / 0,5525 | **0,7063** / 0,6655 | 0,6897 / **0,7346** | 0,6632 / 0,6711 |
| `capsule` | Objeto | 0,8364 / 0,7423 | 0,8498 / 0,7399 | 0,8463 / **0,7559** | **0,8551** / 0,7300 |
| `hazelnut` | Objeto | **0,9626** / **0,9782** | 0,9486 / 0,9657 | 0,9439 / 0,9314 | 0,9474 / 0,9507 |
| `metal_nut` | Objeto | 0,6827 / 0,7263 | **0,7994** / 0,8192 | 0,7789 / **0,8509** | 0,7964 / 0,7923 |
| `pill` | Objeto | **0,9378** / **0,8639** | 0,9259 / 0,7613 | 0,9173 / 0,7610 | 0,9231 / 0,7379 |
| `screw` | Objeto | 0,8704 / 0,6303 | 0,8969 / 0,7327 | **0,9062** / **0,7922** | 0,8930 / 0,7159 |
| `toothbrush` | Objeto | 0,8753 / 0,9694 | 0,9309 / 0,9917 | **0,9346** / **0,9972** | 0,9203 / 0,9944 |
| `transistor` | Objeto | 0,5229 / 0,7617 | 0,7046 / 0,8788 | **0,7106** / **0,9125** | 0,6508 / 0,8658 |
| `zipper` | Objeto | **0,9231** / 0,9036 | 0,8707 / **0,9123** | 0,8576 / 0,9115 | 0,8873 / 0,9073 |
| **Média Texturas (5)** | — | **0,8901** / 0,9030 | 0,8143 / 0,8982 | 0,7789 / 0,9001 | 0,8218 / **0,9134** |
| **Média Objetos (10)** | — | 0,7832 / 0,8093 | **0,8429** / 0,8440 | 0,8393 / **0,8627** | 0,8322 / 0,8344 |
| **Média Geral (15)** | — | 0,8189 / 0,8406 | **0,8333** / 0,8621 | 0,8192 / **0,8752** | 0,8287 / 0,8607 |
| **Mediana Geral (15)** | — | 0,8753 / 0,9036 | 0,8691 / 0,8821 | 0,8463 / **0,9115** | **0,8813** / 0,9073 |
| **Pixel AUROC / Pixel AP** | — | 0,9107 / 0,4534 | **0,9337** / 0,4804 | 0,9259 / 0,4727 | 0,9317 / **0,4808** |

**Principais conclusões globais:**
- **Quebra do vazamento estrutural em objetos:** a média em objetos sobe $+5{,}97$ p.p. em AU-PRO (`0,7832` $\to$ `0,8429`), com saltos expressivos em `transistor` (`0,5229` $\to$ `0,7106` PRO; `0,9125` ImgROC), `bottle` (`0,6554` $\to$ `0,8085`), `cable` (`0,5655` $\to$ `0,7063` PRO; `0,7346` ImgROC), `metal_nut` (`0,6827` $\to$ `0,7994` PRO; `0,8509` ImgROC) e `screw` (`+16,19` p.p. em ImgROC).
- **Fronteira de Pareto em $S=6$:** $w=2, k_L=0{,}50$ maximiza localização (`0,8333` AU-PRO; `0,9337` PxROC; com $k_L=0{,}40$ atingindo `0,4887` PxAP), enquanto $w=3, k_L=0{,}20$ maximiza detecção por imagem (`0,8752` ImgROC).
- **Compromisso em texturas periódicas:** a competição espacial reduz a fidelidade em `carpet` e `tile` frente ao modelo denso, parcialmente recuperada pela variante Anti-Vazamento com $Z=512$ (`0,8218` TexPRO; `0,8813` mediana global).

### 3.2 Estudos de Ablação

| Eixo de Ablação | Configuração ($S / Z / w / k_L / \alpha_{\text{eval}}$) | AU-PRO | ImgROC | PxROC | PxAP | TexPRO | ObjPRO |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Profundidade ($S$)** | $S=5, Z=256, w=2, k_L=0{,}20, \alpha=1{,}0$ | 0,8267 | 0,8589 | 0,9191 | 0,4715 | 0,8578 | 0,8112 |
| | $S=5, Z=512, w=2, k_L=0{,}10, \alpha=1{,}0$ | 0,8298 | 0,8550 | 0,9192 | 0,4664 | 0,8517 | 0,8188 |
| | $S=6, Z=256, w=2, k_L=0{,}50, \alpha=0{,}8$ | **0,8333** | 0,8621 | **0,9337** | 0,4804 | 0,8143 | **0,8429** |
| | $S=7, Z=512, w=2, k_L=0{,}30$, 100 ep. (Anti-Vaz.) | 0,7797 | 0,8028 | 0,9077 | 0,4083 | 0,7192 | 0,8099 |
| **Esparsidade ($k_L$) e Anti-Vazamento** | $S=6, Z=256, w=2, k_L=0{,}40, \tau_{\text{tex}}=2$ | 0,8301 | **0,8631** | 0,9335 | **0,4887** | 0,8087 | 0,8408 |
| | $S=6, Z=512, w=2, k_L=0{,}40$ (Anti-Vaz., 150 ep.) | 0,8287 | 0,8607 | 0,9317 | 0,4808 | 0,8218 | 0,8322 |
| | $S=6, Z=128, w=2, k_L=0{,}15$, Drop 0,1 (Anti-Vaz.) | 0,7831 | 0,8370 | 0,9057 | 0,4029 | 0,7609 | 0,7943 |
| | $S=6, C=64, Z=128, k_L=0{,}05$, Drop 0,1 *(14 cats)*¹ | 0,6906 | 0,7516 | 0,8591 | 0,2840 | 0,6485 | 0,7140 |
| **Convergência (Épocas, Anti-Vaz.)** | $S=6, Z=256, w=2, k_L=0{,}40$, 80 épocas | 0,7901 | 0,8363 | 0,9113 | 0,4148 | 0,8117 | 0,7793 |
| | $S=6, Z=128, w=2, k_L=0{,}15$, 80 épocas | 0,7425 | 0,8226 | 0,8895 | 0,3443 | 0,7376 | 0,7449 |
| **Escala EMA ($\alpha_{\text{eval}}$ em $S=5$)** | $S=5, Z=256, w=2, k_L=0{,}20, \alpha_{\text{eval}}=1{,}00$ | 0,8267 | 0,8589 | 0,9191 | 0,4715 | 0,8578 | 0,8112 |
| | $S=5, Z=256, w=2, k_L=0{,}20, \alpha_{\text{eval}}=0{,}70$ | 0,8157 | 0,8523 | 0,9134 | 0,4568 | 0,8526 | 0,7973 |
| | $S=5, Z=256, w=2, k_L=0{,}20, \alpha_{\text{eval}}=0{,}65$ | 0,8105 | 0,8570 | 0,9099 | 0,4551 | 0,8558 | 0,7879 |
| **Função de Perda ($S=5, Z=256$)** | $\mathcal{L}_1$ ($\alpha_{\text{eval}}=0{,}85, \sigma=10{,}0$) | 0,8265 | 0,8564 | 0,9198 | 0,4705 | **0,8581** | 0,8107 |
| | $\mathcal{L}_1 + \text{Grad}$ ($\alpha_{\text{eval}}=0{,}85$) | 0,7885 | 0,8267 | 0,8901 | 0,4129 | 0,8086 | 0,7784 |
| | $\mathcal{L}_1 + \text{SSIM}$ ($\alpha_{\text{eval}}=0{,}85$) | 0,7618 | 0,8368 | 0,8651 | 0,4439 | 0,7742 | 0,7556 |
| | $\mathcal{L}_2$ ($\alpha_{\text{eval}}=0{,}85$) | 0,6668 | 0,8134 | 0,8300 | 0,2788 | 0,7529 | 0,6238 |

> ¹ *Nota:* A linha `(14 cats)` reporta a média sem `zipper` (pendente na consolidação do relatório; com `zipper` concluída posteriormente em `0,5883` de AU-PRO, a média das 15 categorias é `0,6838`).

**Achados adicionais das ablações:**
- **Esparsidade clássica ($k_L=0{,}05$) colapsa em $1024 \times 1024$** (`0,6906` AU-PRO), enquanto o ponto intermediário $k_L=0{,}25$ em $S=6$ ($\tau_{\text{tex}}=0$) atinge `0,8228` de AU-PRO (`0,8692` ImgROC) e $k_L \in [0{,}40, 0{,}50]$ com $\tau_{\text{tex}}=2{,}0$ alcança o ótimo global.
- **Lote e largura:** $B=32$ não superou $B=16$ (`0,8082` em $S=5, Z=128$; `0,6793` em $S=6, Z=256, k_L=0{,}05$) e dobrar canais base ($C=64$ em 100 épocas) manteve o mesmo patamar de $C=32$ (`0,7949` vs. `0,7952` AU-PRO).
- **Perda $\mathcal{L}_1+\text{SSIM}$ em `carpet` ($S=5$):** embora $\mathcal{L}_1$ lidere na média global, no experimento dedicado em `carpet` na profundidade $S=5$ ($Z=256, w=2, k_L=0{,}20$), $\mathcal{L}_1+\text{SSIM}$ elevou o AU-PRO de `0,6373` para **0,8136** (ImgROC `0,6003` $\to$ **0,8371**), recuperando `metal_contamination` de `0,5693` para **0,9439** de AU-PRO.

### 3.3 Diagnóstico Mecanístico (Sondagem do Gargalo em $S=6$)

A projeção das máscaras de referência sobre o gargalo latente revela dois regimes físicos que explicam os erros residuais do WTA-AE:
1. **Regime 1 — Ruído de quantização esparsa em texturas periódicas:** zerar $86\%$–$96\%$ do gargalo gera picos isolados em regiões normais de `tile` e `carpet`, inflamando a média *top-k%* das imagens boas (`20,72` em `tile` com $k_L=0{,}15$ vs. `16,68` com $k_L=0{,}50$).
2. **Regime 2 — *Anomalous Activation Bypass* em objetos:** sob `ReLU` ilimitada e esparsidade rígida ($k_L=0{,}15$), defeitos de alto contraste geram picos até `10,08`–`11,92`, vencendo a competição espacial com densidade relativa $\rho_{\text{in}}/\rho_{\text{out}} > 1$ e atravessando o gargalo:

| Modelo ($S=6$) | Ativ. / Ponte | `tile` ($\rho_{\text{in}}/\rho_{\text{out}}$) | `bottle` ($\rho_{\text{in}}/\rho_{\text{out}}$) | `cable` ($\rho_{\text{in}}/\rho_{\text{out}}$) | `transistor` ($\rho_{\text{in}}/\rho_{\text{out}}$) | Pico pré-WTA (`bottle / trans.`) | Sat. teto (`bottle / trans.`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| WTA ($w=2, k_L=0{,}15, \alpha=1{,}0$) | ReLU / `3×3` | `0,58×` | **`2,03×`** | `1,25×` | **`1,84×`** | `10,08 / 9,96` | `0,00% / 0,00%` |
| WTA ($w=2, k_L=0{,}50, \alpha=0{,}8$) | ReLU / `3×3` | `0,84×` | **`1,09×`** | **`1,00×`** | **`1,13×`** | `6,37 / 6,67` | `0,00% / 0,00%` |
| WTA ($w=3, k_L=0{,}20, \alpha=0{,}8$) | ReLU / `3×3` | `0,71×` | `1,54×` | `1,09×` | `1,30×` | `11,92 / 10,81` | `0,00% / 0,00%` |
| Anti-Vaz. ($Z=512, k_L=0{,}40$) | HT(0,2) / `1×1` | `0,97×` | `1,40×` | `1,04×` | `1,64×` | **`2,00 / 2,00`** | `2,51% / 2,55%` |
| Anti-Vaz. ($Z=128, k_L=0{,}15$, Dr) | HT(0,2) / `1×1` | `0,90×` | **`3,16×`** | `0,45×` | **`2,39×`** | **`2,00 / 2,00`** | `0,50% / 0,48%` |

Elevar $k_L$ para `0,50` reduz o limiar EMA e permite ao fundo normal competir regularmente ($\rho_{\text{in}}/\rho_{\text{out}} \approx 1{,}00\text{--}1{,}13\times$), enquanto `Hardtanh(0, 2)` trava os picos em `2,00`, mas exige dicionário largo ($Z=512$) para não subativar o fundo normal.

---

## 4. Resultados Qualitativos

Cada painel visualiza quatro colunas alinhadas: **Original** | **Ground Truth Mask** | **Reconstruction** ($\hat{x}$) | **Anomaly Map** (sobreposição com normalização *PowerNorm*, $\gamma=0{,}65$, ancorada no limiar ótimo de segmentação).

### 4.1 Casos de Sucesso

| Categoria e Configuração | Painel Qualitativo |
| :--- | :--- |
| **`grid`** (`WTA S=6, w=2, k_L=0,50`)<br>AU-PRO **`0,9637`** \| ImgROC **`0,9942`** | ![grid heatmap](img/heatmap_grid.png) |
| **`hazelnut`** (`WTA S=6, w=2, k_L=0,50`)<br>AU-PRO **`0,9486`** \| ImgROC **`0,9657`** | ![hazelnut heatmap](img/heatmap_hazelnut.png) |
| **`bottle`** (`WTA S=6, w=3, k_L=0,20`)<br>AU-PRO **`0,8085`** \| ImgROC **`0,9802`** | ![bottle heatmap](img/heatmap_bottle.png) |
| **`zipper`** (`Anti-Vaz. S=6, Z=512, k_L=0,40`)<br>AU-PRO **`0,8873`** \| ImgROC **`0,9073`** | ![zipper heatmap](img/heatmap_zipper.png) |

### 4.2 Casos de Falha Representativos

- **`cable` (`cable_swap`, $S=6, w=2, k_L=0{,}50$):** anomalia puramente relacional — um fio verde na posição do fio azul possui textura e iluminação localmente válidas, permitindo reconstrução parcial pelo gargalo $16 \times 16$, enquanto reflexos especulares nos fios de cobre geram resíduos competitivos.

![cable failure heatmap](img/heatmap_cable_fail.png)

- **`carpet` (`metal_contamination` sob $\mathcal{L}_1$, $S=6, w=2, k_L=0{,}50$):** inversão de erro em trama estocástica — a suavização da trama irregular do tapete produz erro $\mathcal{L}_1$ maior sobre o tecido normal do que sobre o fragmento metálico liso (fenômeno mitigado ao adotar $\mathcal{L}_1 + \text{SSIM}$ em $S=5$, que eleva `metal_contamination` para `0,9439` de AU-PRO).

![carpet failure heatmap](img/heatmap_carpet_fail.png)

---

## 5. Eficiência Computacional e Fronteiras Práticas

- **Tempo de treino e inferência (GPU NVIDIA H200):** as configurações principais em $S=6$ (150 épocas em resolução nativa) treinam em **129,8 a 134,1 s/categoria** ($\sim 33$ minutos para as 15 classes), com acréscimo de apenas **$\sim 3{,}4\%$** frente à arquitetura densa equivalente em $S=6$ (`dcae_s6`: `129,3 s/cat`), e inferem entre **101,4 e 103,1 FPS** ($< 10\text{ ms}$ por imagem $1024 \times 1024$).
- **Fronteiras de modelos em pixels brutos:** métricas pixel a pixel permanecem vulneráveis a (i) reflexos especulares e variações de iluminação, (ii) anomalias puramente semânticas/relacionais com *patches* localmente válidos (`cable_swap`, `transistor/cut_lead`) e (iii) tramas estocásticas de alta frequência sob perda $\mathcal{L}_1$.
- **Trabalhos futuros:** transpor o gargalo competitivo WTA para espaços de características de *Vision Transformers* autossupervisionados (como DINO/DINOv3), investigar competição multiescala ($S=5$ e $S=6$) e avaliar normalização adaptativa por percentil no gargalo anti-vazamento.

---

## 6. Estrutura do Repositório e Como Executar

```text
auto-anomaly/
├── img/                    # Diagrama da arquitetura e painéis qualitativos
├── results/                # Resultados, heatmaps e CSVs consolidados dos experimentos
├── src/
│   ├── __main__.py         # Interface CLI (python -m src ...)
│   ├── config.py           # Configurações e hiperparâmetros do pipeline
│   ├── dataset.py          # Carregamento do MVTec AD em resolução nativa
│   ├── metrics.py          # AU-PRO, Image/Pixel AUROC, AP e F1-máximo
│   ├── results.py          # Consolidação de experimentos em CSV/leaderboard
│   ├── run.py              # Loop de treino, calibração espacial e avaliação
│   ├── visualization.py    # Geração dos painéis 4-colunas com PowerNorm
│   ├── extractors/         # Extratores de características (raw, dinov3)
│   └── models/             # Modelos (wta_ae.py, dcae.py, mem_ae.py)
├── tests/                  # Testes automatizados do pipeline
├── main.tex                # Relatório técnico-científico completo (ABNT/abntex2)
├── pyproject.toml          # Dependências (Python 3.11–3.13, PyTorch CUDA 12.6)
└── test.sh                 # Scripts de submissão Slurm (NPAD/UFRN)
```

### Instalação e Preparação dos Dados
```bash
# Instalar dependências com uv
uv sync
```

Organize o conjunto MVTec AD em `data/<categoria>/{train,test,ground_truth}/`.

### Comandos Principais (CLI)

**1. Melhor modelo de localização (`WTA-AE S=6, w=2, k_L=0,50` — `0,8333` AU-PRO):**
```bash
uv run python -m src -c all -m wta_ae -e raw --full-res --loss l1 \
  --num-stages 6 --base-channels 32 --latent-dim 256 --epochs 150 -b 16 \
  --lr 1e-3 --weight-decay 1e-5 --spatial-dropout 0.0 --denoise-prob 0.5 \
  --texture-damping 2.0 --gaussian-sigma 8.0 --guided-filter-radius 8 \
  --guided-filter-eps 0.01 --top-k-pct 0.001 --loss-floor 0.008 \
  --l1-channel-max-weight 0.5 --calib-spatial-size 64 --calib-spatial-weight 0.3 \
  --calib-z-shift 0.5 --wta-spatial-window 2 --wta-lifetime-sparsity 0.50 \
  --wta-eval-scale 0.8 --wta-activation-cap 0.0 --wta-decoder-kernel 3 \
  --seed 42 -o wta_s6_w2_kl50
```

**2. Melhor modelo de classificação em nível de imagem (`WTA-AE S=6, w=3, k_L=0,20` — `0,8752` Image AUROC):**
```bash
uv run python -m src -c all -m wta_ae -e raw --full-res --loss l1 \
  --num-stages 6 --base-channels 32 --latent-dim 256 --epochs 150 -b 16 \
  --spatial-dropout 0.0 --denoise-prob 0.5 --texture-damping 2.0 \
  --gaussian-sigma 8.0 --top-k-pct 0.001 --loss-floor 0.006 \
  --calib-spatial-size 64 --calib-spatial-weight 0.3 --calib-z-shift 0.5 \
  --wta-spatial-window 3 --wta-lifetime-sparsity 0.20 --wta-eval-scale 0.8 \
  --wta-activation-cap 0.0 --wta-decoder-kernel 3 --seed 42 -o wta_s6_w3_kl20
```

**3. Variante Anti-Vazamento (`Z=512, k_L=0,40`, *Hardtanh*$(0, 2)$ + `decoder_proj` `1×1` — `0,8813` Mediana AU-PRO):**
```bash
uv run python -m src -c all -m wta_ae -e raw --full-res --loss l1 \
  --num-stages 6 --base-channels 32 --latent-dim 512 --epochs 150 -b 16 \
  --spatial-dropout 0.0 --denoise-prob 0.5 --texture-damping 2.0 \
  --gaussian-sigma 8.0 --top-k-pct 0.001 --loss-floor 0.008 \
  --calib-spatial-size 64 --calib-spatial-weight 0.3 --calib-z-shift 0.5 \
  --wta-spatial-window 2 --wta-lifetime-sparsity 0.40 --wta-eval-scale 0.8 \
  --wta-activation-cap 2.0 --wta-decoder-kernel 1 --seed 42 -o wta_s6_antivaz_z512
```

**4. Consolidar métricas e rodar testes unitários:**
```bash
uv run python -m src --summarize-results --output-dir results
uv run pytest
```

---

## 7. Referências e Créditos

- **Makhzani, A.; Frey, B. J.** *Winner-Take-All Autoencoders*. Advances in Neural Information Processing Systems (NeurIPS), 2015.
- **Bergmann, P.; Fauser, M.; Sattlegger, D.; Steger, C.** *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.
- **He, K.; Sun, J.; Tang, X.** *Guided Image Filtering*. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 2013.
- **Kingma, D. P.; Ba, J.** *Adam: A Method for Stochastic Optimization*. International Conference on Learning Representations (ICLR), 2015.
- **Wang, Z.; Bovik, A. C.; Sheikh, H. R.; Simoncelli, E. P.** *Image Quality Assessment: From Error Visibility to Structural Similarity*. IEEE Transactions on Image Processing (TIP), 2004.

---

**Autor:** Murilo de Lima Barros · **Orientador:** Prof. Dr. Helton Maia Peixoto · **Instituição:** UFRN · **Infraestrutura:** NPAD/UFRN
