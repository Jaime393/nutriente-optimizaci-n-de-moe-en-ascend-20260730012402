# 🧪 Nutriente Exótico: Optimización de MoE en ascend

**Región de origen:** China  
**Cazado el:** 20260730012402  

---

## 📦 Tesoros encontrados en GitHub:
- No se encontraron repositorios relacionados.

---

## 🌍 ¿Por qué es valioso?
Este tema es escaso porque proviene de ecosistemas de desarrollo no occidentales. Contiene aproximaciones únicas a la IA que no están en los papers mainstream de EEUU/Europa.

> **Corrección del encabezado original.** Este README decía "No se encontraron repositorios relacionados". Sí los hay, y están abajo con fuentes: `vllm-project/vllm-ascend` (3.063 estrellas), `pemkung123/DeepEP-Ascend`, `Mr-Xiao2021/ascend-moe`, `Qeeweew/MoE-Ascend-Opt` — búsqueda en vivo en GitHub el 9 de noviembre de 2026 (término "MoE Ascend": 35 repos). La frase era de la plantilla del bot que creó el repo, no un resultado de búsqueda.
>
> **Matiz a "Región de origen: China".** El trabajo de optimización en Ascend sí es chino (Huawei), pero MoE no nació en China: la mezcla de expertos la propusieron Jacobs, Jordan, Nowlan y Hinton en 1991, y su versión moderna es de Google — Shazeer et al. 2017, Switch Transformer 2021. Lo que es chino es el hardware y su optimización, no la arquitectura.
>
> **Matiz a "No están en los papers mainstream de EEUU/Europa".** Falso para MoE: sus papers fundacionales son de Google (ICLR 2017, JMLR 2022) y DeepSeek-V3 es un informe técnico en arXiv. Lo verdadero es que la optimización específica para Ascend — CloudMatrix-Infer, xDeepServe, MindSpeed — viene de Huawei e instituciones chinas.

*Pieza escrita el 9 de noviembre de 2026. Cada número tiene su fuente en FUENTES.md.*

## 1. Qué es MoE

Un modelo denso usa todos sus parámetros para cada token. Un MoE (mixture of experts, mezcla de expertos) no: en cada capa MoE, un **router** —una red pequeña— puntúa a los expertos disponibles y envía cada token solo a unos pocos (top-k). Los demás expertos no se ejecutan para ese token. El resultado es que el modelo puede tener muchísimos parámetros en total y, a la vez, un coste por token parecido al de un modelo mucho más pequeño. Parámetros totales y parámetros activos dejan de ser el mismo número.

La idea es vieja y su escala es nueva:

| Año | Hito | Qué cambió |
|---|---|---|
| 1991 | Jacobs, Jordan, Nowlan y Hinton | La mezcla de expertos: una red de gating reparte el espacio entre sub-redes |
| 2017 | Shazeer et al. (Google), "Outrageously Large Neural Networks" | MoE disperso en deep learning: hasta 131.072 expertos y 137.000 M de parámetros en una sola capa, con top-2 |
| 2020 | GShard (Google) | 600.000 M de parámetros en 2.048 núcleos TPU, con top-2 y paralelismo de expertos |
| 2021 | Switch Transformer (Google) | Top-1: un solo experto por token. Switch-C: 2.048 expertos, ~1,6 billones de parámetros, ~7.000 M activos por token; hasta 7× más rápido en preentrenamiento que T5-Base a igual calidad |
| 2024 | Mixtral 8x7B (Mistral) | 8 expertos por capa, top-2: ~47.000 M de parámetros en total, ~13.000 M activos por token |
| 2024 | DeepSeek-V3 | 671.000 M en total, 37.000 M activos por token: 256 expertos enrutados + 1 experto compartido, top-8 |

DeepSeek añadió dos refinamientos que hoy son el estándar: **expertos de grano fino** (muchos expertos pequeños en vez de pocos grandes) y **expertos compartidos** (uno o dos que procesan todos los tokens, para que los enrutados no tengan que reaprender el conocimiento común). También eliminó la pérdida auxiliar de balanceo: el router ajusta un sesgo dinámico según la carga de cada experto, sin tocar la pérdida principal.

## 2. Qué es Ascend

Ascend es la línea de aceleradores de IA de Huawei (HiSilicon), construida sobre la arquitectura **Da Vinci**. El primero, el Ascend 910 (2019), rendía 256 TFLOPS en FP16. La generación actual es el **Ascend 910C**: no es un diseño nuevo, sino dos matrices (dies) de 910B empaquetadas juntas en un solo chip, con suministro masivo desde mayo de 2025 según la prensa especializada.

**Advertencia honesta: Huawei no publica una hoja de datos del 910C.** Las cifras que circulan son filtraciones y estimaciones, y se contradicen entre sí (algunas fuentes dicen 96 GB de HBM2e y ~1.800 GB/s; otras, 128 GB y 3,2 TB/s; en FP16 se lee desde 320 hasta ~800 TFLOPS). La cifra más sólida es la del propio artículo de Huawei sobre CloudMatrix, que da por matriz (die): 376 TFLOPS en BF16/FP16, 64 GB de HBM y 1,6 TB/s de ancho de banda — es decir, por chip 910C: ~752 TFLOPS, 128 GB y 3,2 TB/s. En INT8, el mismo artículo da 1.504 TFLOPS por chip. Donde las fuentes discrepan, este README usa la del artículo de Huawei y lo dice.

Dos rasgos del chip que condicionan toda la optimización:

- **El 910C no tiene soporte nativo para FP8.** DeepSeek-R1 se entrenó en FP8, así que para servirlo en Ascend hay que cuantizarlo a INT8 con cuantización post-entrenamiento (PTQ).
- **La interconexión es el producto, no el chip.** Un MoE no se sirve en un solo chip: los expertos viven repartidos y cada capa MoE es un viaje de ida y vuelta por la red.

La pila de software, de abajo arriba: **CANN** (Compute Architecture for Neural Networks, el runtime de Huawei, equivalente a CUDA), **torch_npu** (la extensión de PyTorch para Ascend), **MindSpore** (el framework propio de Huawei), **HCCL** (la biblioteca de comunicación colectiva, equivalente a NCCL) y, encima, los motores de inferencia y entrenamiento.

## 3. Por qué MoE es el problema que Ascend tiene que resolver

Servir un MoE grande es un problema de red y de memoria antes que de cómputo. Cada capa MoE es un punto de sincronización: los tokens se envían a las NPU que alojan sus expertos (dispatch, con un all-to-all), se procesan allí y vuelven (combine, con un segundo all-to-all). En DeepSeek-V3 hay 256 expertos enrutados en cada una de las 58 capas MoE. Si los expertos no caben en un nodo, cada capa cruza la red dos veces por cada paso.

La respuesta de Huawei no es un chip más rápido, sino una arquitectura de sistema: **CloudMatrix384**, un supernodo con 384 NPU Ascend 910C y 192 CPU Kunpeng unidos por una red de bus unificado (UB) de alta velocidad y baja latencia, en malla completa entre pares. Sobre esa red, el servicio **CloudMatrix-Infer** desagrega la inferencia en tres subsistemas que escalan por separado —prefill, decode y caché— y corre paralelismo de expertos a gran escala (EP320: los expertos repartidos entre 320 NPU) con despacho de tokens por UB.

El segundo sistema de producción, **xDeepServe**, va más lejos en la desagregación: separa atención y MoE en NPU distintas —288 NPU para los expertos y 480 para la atención, 768 matrices en total— y sirve DeepSeek-V3/R1, GLM, Kimi y Qwen en producción.

## 4. La pila de software

| Capa | Qué es | Dato verificado |
|---|---|---|
| CANN | Runtime de Huawei para Ascend (equivale a CUDA) | Versión emparejada con cada versión del plugin (p. ej. CANN 8.5.1 en la era v0.19) |
| torch_npu | Extensión de PyTorch para Ascend | Requisito de vLLM-Ascend, con versión emparejada |
| MindSpore | Framework propio de Huawei | Base de MindSpeed |
| MindSpeed | Biblioteca de aceleración de entrenamiento en Ascend (Core sobre Megatron-LM, LLM, MM, RL) | MindSpeed RL: 1,42–3,97× más rendimiento que VeRL/OpenRLHF |
| vLLM-Ascend | Plugin comunitario de vLLM para Ascend, bajo la organización vllm-project | Repo creado en febrero de 2025; 3.063 estrellas el 9-nov-2026; soporta modelos MoE |
| SGLang en Ascend | Otro motor de inferencia, adaptado a Ascend | Se usa en producción para GLM-5.3 en 910B |
| MindIE | Motor de inferencia oficial de Huawei | MindIE Motor aparece como objetivo de despliegue en las guías de vLLM-Ascend |
| DeepEP-Ascend | Puerto de DeepEP (all-to-all de alto rendimiento para MoE) a Ascend | Repo abierto en GitHub |

## 5. Los números medidos

Todos son números de los propios artículos de Huawei, no de prensa. Son la mejor evidencia pública que existe de MoE en Ascend — y también la menos independiente, porque la publica el fabricante.

| Sistema | Modelo | Medición |
|---|---|---|
| CloudMatrix-Infer | DeepSeek-R1 (INT8) | Prefill: 6.688 tokens/s por NPU (prompt de 4K). Decode: 1.943 tokens/s por NPU con TPOT < 50 ms. Con TPOT < 15 ms: 538 tokens/s por NPU. Precisión INT8 comparable a la API oficial de DeepSeek-R1 en 16 benchmarks |
| xDeepServe | DeepSeek-V3/R1 | Pico de decode: 2.400 tokens/s por chip con TPOT ~50 ms; en producción, TTFT < 2 s y TPOT de 35 ms en la mayoría de los casos |
| MindSpeed RL | Qwen3-MoE-30B | 688 frente a 173 tokens/s: 3,97× más rendimiento que el estado del arte |
| MindSpeed RL | DeepSeek-R1-MoE-671B | Entrenamiento con 384 NPU, 200–250 tokens/s estables |
| MindVL | MindVL-671B-A37B (MoE) | Iguala a Qwen2.5VL-72B usando solo el 3% de sus datos de entrenamiento |

Como referencia externa, la prensa —de segunda mano, sin documento original de DeepSeek— sitúa al 910C en torno al 60% del rendimiento en inferencia de una NVIDIA H100.

## 6. Límites honestos

- **Las cifras del 910C no están verificadas por una hoja de datos.** Huawei no publica una. Las estimaciones de prensa se contradicen en memoria (96 GB frente a 128 GB), ancho de banda (1.800 GB/s frente a 3,2 TB/s) y cómputo (320 frente a ~800 TFLOPS en FP16). Este README usa las del artículo de Huawei y marca el resto como estimación.
- **Los números de rendimiento los publica Huawei.** CloudMatrix-Infer, xDeepServe y MindSpeed RL son artículos de Huawei o con participación de Huawei. No hay, que se haya encontrado, un benchmark abierto e independiente de un MoE en Ascend.
- **La brecha de FP8.** El 910C no ejecuta FP8 nativo; los modelos entrenados en FP8 (DeepSeek-V3/R1) tienen que pasar por cuantización INT8. Es un paso más, con su propio coste de precisión — el artículo afirma que la precisión se mantiene, pero la afirmación es del fabricante.
- **El software es más joven que CUDA.** vLLM-Ascend es un plugin comunitario creado en febrero de 2025; las versiones de CANN, torch_npu y vLLM tienen que ir emparejadas. La madurez del ecosistema no es la de NVIDIA.
- **El contexto es la restricción de exportación.** Huawei construye su propia pila porque las restricciones de exportación de EE. UU. sobre chips avanzados y memoria HBM le cierran la puerta a NVIDIA (cobertura de prensa, noviembre de 2026). Eso explica el esfuerzo; no es una medida de su calidad.

## 7. NO SÉ

- Las cifras exactas del Ascend 910C (sin hoja de datos de Huawei, las estimaciones se contradicen).
- El precio del 910C (las estimaciones de prensa, 12.000–18.000 dólares, no están verificadas).
- Si el 910C rinde de verdad en torno al 60% de una H100 en inferencia (afirmación de prensa de segunda mano, sin documento original de DeepSeek).
- Si existe un benchmark abierto e independiente de un MoE en un solo 910C, fuera de los artículos de Huawei.
- El estado del Ascend 920C (hay menciones en prensa a HBM3 y ~4.000 GB/s, sin cifras verificadas).
- Qué buscó exactamente el bot el 30 de julio de 2026, cuando escribió "No se encontraron repositorios relacionados".
- El significado exacto de "Cazado el: 20260730012402" más allá de la fecha del commit (06:24:17Z del mismo día).
