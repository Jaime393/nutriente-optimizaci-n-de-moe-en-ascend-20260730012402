# Fuentes — Optimización de MoE en Ascend

Consultadas el 9 de noviembre de 2026. Cada fuente dice qué afirma; las
secundarias van marcadas como tales. Ninguna cifra del README carece de
fuente.

## Primarias (artículos y documentación oficial)

1. **Serving Large Language Models on Huawei CloudMatrix384** — Huawei,
   arXiv:2506.12708, junio de 2025.
   URL: https://arxiv.org/html/2506.12708v1
   Afirma: CloudMatrix384 integra 384 NPU Ascend 910C y 192 CPU Kunpeng en
   una red de bus unificado (UB); cada matriz del 910C da 376 TFLOPS en
   BF16/FP16, 64 GB de HBM y 1,6 TB/s (por chip: ~752 TFLOPS, 128 GB,
   3,2 TB/s; INT8: 1.504 TFLOPS); CloudMatrix-Infer logra con DeepSeek-R1
   6.688 tokens/s por NPU en prefill (prompt de 4K), 1.943 tokens/s por NPU
   en decode con TPOT < 50 ms, 538 tokens/s con TPOT < 15 ms, y precisión
   INT8 comparable a la API oficial de DeepSeek-R1 en 16 benchmarks;
   paralelismo de expertos a gran escala (EP320) con despacho por UB.

2. **Huawei Cloud Model-as-a-Service on the CloudMatrix384 SuperPod
   (xDeepServe)** — equipo xDeepServe de Huawei, arXiv:2508.02520.
   URL: https://arxiv.org/html/2508.02520v6
   Afirma: pico de decode de 2.400 tokens/s por chip con TPOT ~50 ms;
   DeepSeek-V3/R1 se despliega en 768 matrices (288 para MoE y 480 para
   atención); el 910C no soporta FP8 nativo, así que DeepSeek-R1 se
   cuantiza a INT8 con PTQ; en producción, TTFT < 2 s y TPOT de 35 ms en
   la mayoría de los casos.

3. **MindVL: Towards Efficient and Effective Training of Multimodal Large
   Language Models on Ascend NPUs** — Huawei, arXiv:2509.11662,
   septiembre de 2025.
   URL: https://arxiv.org/pdf/2509.11662
   Afirma: MindSpeed-MLLM entrena modelos densos y MoE a gran escala en
   Ascend; MindVL-671B-A37B (MoE) iguala a Qwen2.5VL-72B usando solo el
   3% de sus datos de entrenamiento.

4. **MindSpeed RL: Distributed Dataflow for Scalable and Efficient RL
   Training on Ascend NPU Cluster** — Huawei, arXiv:2507.19017, julio
   de 2025.
   URL: https://www.alphaxiv.org/abs/2507.19017v1
   Afirma: 1,42–3,97× más rendimiento que VeRL/OpenRLHF; Qwen3-MoE-30B:
   688 frente a 173 tokens/s (3,97×); DeepSeek-R1-MoE-671B entrenado con
   384 NPU a 200–250 tokens/s estables.

5. **Switch Transformers: Scaling to Trillion Parameter Models with
   Simple and Efficient Sparsity** — Fedus, Zoph y Shazeer (Google),
   arXiv:2101.03961, enero de 2021 (JMLR 2022).
   URL: https://arxiv.org/abs/2101.03961v1
   Afirma: top-1 (un solo experto por token); Switch-C con 2.048 expertos
   y ~1,6 billones de parámetros; hasta 7× más rápido en preentrenamiento
   que T5-Base con los mismos recursos; 4× más rápido que T5-XXL.

6. **Outrageously Large Neural Networks: The Sparsely-Gated
   Mixture-of-Experts Layer** — Shazeer et al. (Google),
   arXiv:1701.06538, enero de 2017.
   URL: https://huggingface.co/papers/1701.06538
   Afirma: capa MoE con hasta miles de expertos; un MoE de hasta
   137.000 M de parámetros aplicado entre capas LSTM apiladas.

7. **vLLM Ascend Plugin** — PyPI, proyecto `vllm-ascend`.
   URL: https://pypi.org/project/vllm-ascend/0.7.3rc1/
   Afirma: plugin de backend para correr vLLM en NPU Ascend; el repo
   `vllm-project/vllm-ascend` se creó en febrero de 2025 por la
   comunidad de vLLM; modelos Transformer, MoE, de embedding y
   multimodales corren en Ascend; requiere CANN, torch_npu y vLLM con
   versiones emparejadas.

## Secundarias (resúmenes y revisiones, marcadas como tales)

8. **Large Language Models: From Internal Architecture and Distributed
   Training Optimisation to Adaptation Strategies** — revisión, MDPI,
   agosto de 2026.
   URL: https://www.mdpi.com/2076-3417/16/15/7849
   Afirma: Mixtral 8x7B — 8 expertos por capa, top-2, 47.000 M de
   parámetros en total y 13.000 M activos por token; DeepSeek-V3 — 671.000
   M en total, 37.000 M activados por token; cita el informe técnico de
   DeepSeek-V3 (arXiv:2412.19437).

9. **Mixture of Experts** — explainer con verificación contra la encuesta
   de MoE (arXiv:2407.06204).
   URL: https://narrativegoldmine.com/notes/pages/Mixture-of-Experts
   Afirma: origen en Jacobs, Jordan, Nowlan y Hinton (1991); Shazeer et
   al. 2017 con hasta 131.072 expertos; GShard con 600.000 M de
   parámetros en 2.048 núcleos TPU; Switch Transformer con top-1;
   Mixtral 8x7B y DeepSeek-V3 como ejemplos.

10. **MoE Routing & Expert Parallelism 2026: DeepSeek Innovations** —
    explainer verificado contra el informe técnico de DeepSeek-V3
    (arXiv:2412.19437).
    URL: https://teachaitools.blog/blog/moe-routing-expert-parallelism-auxiliary-loss-free-2026
    Afirma: DeepSeek-V3 — 256 expertos enrutados + 1 compartido, top-8,
    37.000 M activos de 671.000 M; balanceo sin pérdida auxiliar con
    sesgo dinámico; DualPipe solapa cómputo y comunicación all-to-all.

11. **MoE Expert Parallelism Deployment, in depth** — runbook de
    despliegue con vLLM, 2026-10-02.
    URL: https://www.aicassindra.com/blogs/gpu/gpu_moe_ep_deploy.html
    Afirma: cada capa MoE es un punto de sincronización con dos all-to-all
    (dispatch y combine) por paso; un experto de DeepSeek-V3 tiene
    3 × 7.168 × 2.048 ≈ 44 M de parámetros (~44 MB en FP8); con 16 GPU,
    cada una guarda ~41 GB de expertos en 58 capas.

12. **Huawei Ascend 910B / 910C: The Complete Guide** — compilación
    secundaria, revisada en septiembre de 2026.
    URL: https://www.clarigital.com/hardware/ai-chips/huawei-ascend/ascend-910b-910c/
    Afirma: el 910C son dos matrices de 910B empaquetadas juntas; Huawei
    no ha publicado hoja de datos propia de ninguno de los dos chips; las
    cifras de cómputo y memoria del 910C (~800 TFLOPS FP16, 128 GB,
    ~3,2 TB/s) son una compilación de prensa secundaria, no una cifra de
    Huawei.

13. **Huawei Ascend 910C** — página de especificaciones con aviso
    expreso de que son estimaciones.
    URL: https://awesomeagents.ai/hardware/huawei-ascend-910c/
    Afirma: 96 GB de HBM2e, ~1.800 GB/s de ancho de banda, ~800 TFLOPS
    en FP16 (estimaciones a partir de documentación filtrada y análisis
    de terceros; Huawei no publica las especificaciones).

14. **Huawei Ascend 910C and 950 vs NVIDIA (2026)** — comparativa.
    URL: https://www.aquanode.io/blog/huawei-ascend-vs-nvidia
    Afirma: el 910C llega a ~60% del rendimiento en inferencia de una
    NVIDIA H100 según pruebas de DeepSeek relayadas por la prensa, sin
    documento original de DeepSeek localizado (de segunda mano); las
    cifras de 800 TFLOPS FP16 y 3,2 TB/s son de una filtración, no de
    Huawei.

15. **Huawei's Ascend 910C: A Bold Challenge to NVIDIA in the AI Chip
    Market** — Unite.AI.
    URL: https://www.unite.ai/huaweis-ascend-910c-a-bold-challenge-to-nvidia-in-the-ai-chip-market/
    Afirma: el Ascend 910 original (2019) rendía 256 TFLOPS en FP16 con
    arquitectura Da Vinci; el 910C, hasta 320 TFLOPS en FP16 según
    algunas fuentes.

16. **Búsqueda en GitHub en vivo** — término "MoE Ascend", 9 de noviembre
    de 2026 (medición propia, sin URL: búsqueda por API).
    Afirma: 35 repositorios en total. Los relevantes: `vllm-project/
    vllm-ascend` (3.063 estrellas), `pemkung123/DeepEP-Ascend` (all-to-all
    de alto rendimiento para MoE en Ascend), `Mr-Xiao2021/ascend-moe`,
    `Qeeweew/MoE-Ascend-Opt` (optimización de inferencia MoE en Ascend),
    `IceyCNZ/AscendMOEA-docs`, `fxslava/ascend-moe-engine`. Búsqueda
    "vllm-ascend": 326 repos, el oficial `vllm-project/vllm-ascend`
    con 3.063 estrellas.

## Visto y no usado

- **vLLM-Ascend Deployment (GLM-5)** — DeepWiki.
  URL: https://deepwiki.com/zai-org/GLM-5/3.3.2-vllm-ascend-deployment
  Consultado y no citado: describe un despliegue concreto de GLM-5 con
  vLLM-Ascend en Atlas 800 A3; útil como ejemplo, no como fuente de
  cifras del README.

- **DeepSeek V3 Mixture-of-Experts Market Disruption Guide** — Gemral.
  URL: https://api.gemral.com/edge/ai/deepseek-v3-open-source-moe-china-ai-disruption
  Consultado y no citado: resume el informe de DeepSeek-V3, pero sus
  cifras se tomaron de las fuentes primarias y de la revisión MDPI
  (n.º 8), no de esta página.
