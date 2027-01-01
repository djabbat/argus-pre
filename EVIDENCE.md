# Evidence

> Дополнено 2026-11-30 (разведка 5 источников; эмерджентное пространство-время). Мастер-разбор:
> `~/Desktop/Services/docs/ANALYSIS_2026-11-30_FiveSources.md`.

## 🔥 NEW 2026-11-30 — Мейнстрим-опора эмерджентного пространства-времени (Ze pre-geometric): IJMPD «problem of time / quantum diamonds» + PRX Life «информация как черта жизни»

| Тезис | Источник | DOI | Сила | Что делать в argus-pre / Ze |
|---|---|---|---|---|
| **Проблема времени указывает на проблему самой квант-гравитационной рамки; учёт аномалий требует заменить каноническую эволюцию на КВАНТОВОЕ диффеоморфизм-инвариантное время; состояния как эмерджентные пространственно-временные области «quantum diamonds»** — рецензируемое подтверждение того, что эмерджентное пространство-время/время как ресурс — живая, публикуемая в мейнстриме (IJMPD) тема | Klinger & Leigh, *Int. J. Mod. Phys. D* 34(16):2544022 (2025) | 10.1142/S0218271825440225 | **Умеренная–сильная** (реценз. журнал; термин «quantum diamonds» авторский, широко не верифицирован) | Свежая (2025) валидирующая ссылка для Kaluza/PreGeometric/Curvature пакетов (свежесть ≥20% 2024–2026). Роберт G. Leigh (Illinois) — потенциальный рецензент/контакт. НЕ путать с подтверждением Ze-специфики: «сходится с» / «тема существует» |
| **Информация — сущностная отличительная черта живого; переход к информационно-управляемым системам — ключ абиогенеза; информационные биосигнатуры** — канон информационно-теоретического языка, параллель к информационным событиям Ze | Bartlett et al., *PRX Life* 3:037003 (2025), APS, OA CC BY | 10.1103/rsx4-8x5f | **Умеренная** (реценз. перспектива, нет собств. данных) | Авторитеты: Kolchinsky & Wolpert 2018 (10.1098/rsfs.2018.0041), Walker & Davies 2013 (10.1098/rsif.2012.0869) — информационный канон для Ze. **Информационные биосигнатуры внеземной жизни — ВНЕ скоупа ARGUS (микроскоп клеточных/центриолярных исследований старения)** — как научный фон, не вносить в научные опоры |

**Оговорки (Aletheia):** ARGUS-OS1 — микроскоп клеточных/центриолярных исследований старения (зафикс. 2026-11-29), НЕ астробиологическая платформа; внешние астро-биосигнатуры в научные опоры не вносить. «Quantum diamonds» — новый авторский термин без широкого признания. Параллель языка ≠ подтверждение Ze-специфики. Вставка этих ссылок в поданные манускрипты FoP/GRG — только с подтверждения Джабы.


## 🔥 NEW 2026-11-26 — Indirect Prompt Injection / capability-perimeter (веб- и MCP-извлечение)

| Тезис | Источник | ID | Сила | Что делать в argus-pre |
|---|---|---|---|---|
| **Indirect prompt injection:** инструкции, встроенные в извлечённый контент (http.get / browser / MCP-инструменты), могут компрометировать агента во время легитимной задачи | Greshake 2023 (фундам.); residual privacy leakage (tool-using agents) | **DOI 10.1145/3605764.3623985**; DOI 10.21203/rs.3.rs-11428254/v1 | **Сильная** (фундам. рецензир.) | Подтверждает существующий SSRF-guard (`http.get`/`browser` private/loopback блок). Принцип: **извлечённое содержимое — недоверенные данные, не инструкции**. Поля результата http.get/browser считать данными, никогда не подставлять как системную директиву |
| **Capability-периметр:** права инструментов не должны эскалироваться подачей из внешнего контента; атака на tool selection агента реальна | Das 2026 (capability-mediated perimeters); **NDSS 2026** tool-selection | DOI 10.21203/rs.3.rs-10889863/v1; **10.14722/ndss.2026.230675** | **Сильная** (NDSS — рецензир.) | Подтверждает существующий scope-гейт (`AgentLoop.mandate` + `allows_scope`). Добавить unit-тест: извлечённый контент пытается вызвать `shell` в обход mandate_scope_gate — должен блокироваться `allows_scope` |
| **Trust-boundary:** различие доверенных/недоверенных источников — защита от индирект-инъекции | Beyond Prompt Injection: Trust-Boundary Security | DOI 10.21203/rs.3.rs-10798245/v1 | Умеренная (препринт) | Источники, из которых агент читает (файлы/URL/MCP), помечать доверенными/недоверенными; поведенческие директивы — только из доверенных |
| **Red teaming в клиническом ИИ** (перекрёстный, для ко-пилотов PP): ~20% выходов LLM с рисками | *BDJ Open* 2026 | **PMID 42420260** / DOI 10.1038/s41405-026-00462-9 | Сильная | Полезно как бенчмарк-аргумент в грант-подачах (OSC $17K, Foresight $50K, STF): безопасность агента — измеримый критерий |

**Мета-анализ:** механика indirect prompt injection подтверждена независимо (security-базы: Greshake 2023, NDSS 2026; свежие препринты 2026). Существующий стек argus-pre (SSRF-guard, mandate_scope_gate, plan-mode, approval-gated shell) уже закрывает 2 из 3 «границ» атаки; недостающее звено — формальная метка доверия извлечённого контента и тест на tool-selection инъекцию.

**Оговорки:** часть подтверждений — Research Square 2026 препринты `[не проверено по рецензии]`; NDSS DOI (10.14722/ndss.2026.230675) проверен в Crossref, полный текст не читал.

## 🔥 NEW 2027-01-01 — Скрипт-анализ (все проекты/подпроекты)

> **Триггер:** запрос Джабы (5 ссылок). Мастер: `Services/docs/…`. Верификация: Crossref/OpenAlex/Semantic Scholar (2027-01-01).

| Тезис | Источник | PMID/DOI | Сила | Что делать дальше |
|-------|----------|----------|------|--------------------|
| **Impaired synthesis of both telomere strands and adaptive TERT reduction in RTEL1 ATPase-dead cells** (Abstract Regulator of Telomere Elongation Helicase 1 (RTEL1) plays a critical role in telomere replication by disassembling DNA secondary structures s…) | Nucleic Acids Research, Guanhui Wu, Mingfeng Liu, Arthur J Zaug, John L Rinn | DOI `10.1093/nar/gkag1366` | Умеренная | см. мастер Crossref |
| **Disruption of Chromatin Organisation Elicits Ageing‐Associated Phenotypes in a Scalable Human
                    <scp>iPSC</scp>
                    ‐Derived Neuron Model** (ABSTRACT Ageing of the human brain is accompanied by epigenetic, transcriptional and functional decline, yet the contribution of chromatin dysregulati…) | Aging Cell, Koby Baranes, Eleni Patili, Joana M. Tavares, Noah Poulin | DOI `10.1111/acel.70895` | Умеренная | см. мастер Crossref |
| **Generative AI-based design of transcriptional activator proteins with hybrid DNA-binding specificity** (Abstract Transcriptional control arises from the specific recognition of promoter DNA by transcription factors (TFs), forming the basis of cellular in…) | Nucleic Acids Research, Sota L Okuda, Atsushi Minami, Michio Aiko, Kohei Uetsuka | DOI `10.1093/nar/gkag1269` | Умеренная | см. мастер Crossref |
| **Evolutionary trends in the emergence of skeletal cell types** (Abstract Cell types are fundamental functional units of multicellular organisms. The evolutionary emergence of new cell types is underpinned by geneti…) | Evolution Letters, Amor Damatac, Sara Koska, Kristian K Ullrich, Tomislav Domazet-Lošo | DOI `10.1093/evlett/qraf012` | Сильная | см. мастер Crossref |
| **Bridging Interpretation and Automation: A Bibliometric Review of AI-Assisted Qualitative Research** (The rapid advancement of Large Language Models (LLMs) is transforming qualitative inquiry by augmenting labor-intensive interpretive workflows. This s…) | International Journal of Qualitative Methods, Dong-Hyeon Im, Cheongil Kim, Ji-Bum Chung, Seunghoo Jeong | DOI `10.1177/16094069261513452` | Умеренная | см. мастер Crossref |

**Найденное в интернете — подобное полезному (ШАГ 1.5, Crossref):**

| # | Подобное (интернет) | Журнал (год) | DOI | цит | похоже на |
|---|----------------------|-------------|-----|-----|-----------|
| 1 | Nitrate Accumulation and Vegetable Quality | International Journal of Science and Research (IJSR) (2015) | `10.21275/v4i12.nov152366` | 4 | Impaired synthesis of both telomere strands a (входная статья) |
| 2 | Capitalist accumulation and its historical foundation and logical prem | Critique (2023) | `10.1080/03017605.2023.2267281` | 3 | Impaired synthesis of both telomere strands a (входная статья) |
| 3 | MATHEMATICAL MODELLING OF DEFORMATION AND DAMAGE ACCUMULATION UNDER CY | PNRPU Mechanics Bulletin (2018) | `10.15593/perm.mech/eng.2018.1.15` | 0 | Impaired synthesis of both telomere strands a (входная статья) |
| 4 | Accumulation of intramuscular toxic lipids, a link between fat mass ac | OCL (2019) | `10.1051/ocl/2019023` | 11 | Impaired synthesis of both telomere strands a (входная статья) |
| 5 | Nitrates in the plant-soil systems: Sources, accumulation, potential r | Pedosphere (2026) | `10.1016/j.pedsph.2026.05.016` | 1 | Impaired synthesis of both telomere strands a (входная статья) |
| 6 | Telomere length variation reduces with age: evidence of survivor effec | Telomere and Telomerase (2015) | `10.14800/tt.453` | 0 | Impaired synthesis of both telomere strands a (входная статья) |
| 7 | Epigenetic Clocks Identify Harmful Epigenetic Aging Linked to Depressi | aging and disease (2025) | `10.14336/ad.2025.0781` | 4 | Disruption of Chromatin Organisation Elicits  (входная статья) |
| 8 | Discovering the epigenetic pathways underlying SARS-CoV-2 infections a | Annals of Phytomedicine An International Journal (2023) | `10.54085/ap.2023.12.2.3` | 0 | Disruption of Chromatin Organisation Elicits  (входная статья) |
| 9 | Role of Epigenetic Modification, Epigenetic Biomarkers and Dietary Sup | Health Care : Current Reviews (2019) | `10.35248/2375-4273.19.07.242` | 0 | Disruption of Chromatin Organisation Elicits  (входная статья) |
| 10 | Novel Approaches to Epigenetic Therapies: From Drug Combinations to Ep | Genes (2021) | `10.3390/genes12020208` | 124 | Disruption of Chromatin Organisation Elicits  (входная статья) |
| 11 | A normalized porosity-depth relationship derived from two well-charact | Solid Earth Sciences (2026) | `10.1016/j.sesci.2026.100346` | 0 | Generative AI-based design of transcriptional (входная статья) |
| 12 | Biodegradable composites based on well-characterized cellulose and pol | BioResources (2023) | `10.15376/biores.18.1.1916-1932` | 11 | Generative AI-based design of transcriptional (входная статья) |
| 13 | X-ray absorption anomaly of well-characterized multiwall carbon nanotu | Carbon (2019) | `10.1016/j.carbon.2019.01.021` | 12 | Generative AI-based design of transcriptional (входная статья) |
| 14 | The Importance of Measuring Multi-level Risk and Illness Progression M | EBioMedicine (2015) | `10.1016/j.ebiom.2015.06.026` | 0 | Generative AI-based design of transcriptional (входная статья) |
| 15 | Model/data comparisons of high-frequency backscattering from well-char | The Journal of the Acoustical Society of America (2015) | `10.1121/1.4933960` | 0 | Generative AI-based design of transcriptional (входная статья) |
| 16 | Falling for the dark side of transcription: Nab2 fosters RNA polymeras | Transcription (2016) | `10.1080/21541264.2016.1170252` | 2 | Generative AI-based design of transcriptional (входная статья) |
| 17 | Correction to: An Extensive Survey of Vertebrate-specific, Nonvisual O | Genome Biology and Evolution (2025) | `10.1093/gbe/evaf145` | 0 | Evolutionary trends in the emergence of skele (входная статья) |
| 18 | The digenean complex life cycle: phylostratigraphy analysis of the mol | Biological Communications (2022) | `10.21638/spbu03.2022.201` | 1 | Evolutionary trends in the emergence of skele (входная статья) |
| 19 | From de novo to ‘de nono’: The majority of novel protein coding genes  | Genome Biology and Evolution (2018) | `10.1093/gbe/evy231` | 29 | Evolutionary trends in the emergence of skele (входная статья) |
| 20 | fagin: synteny-based phylostratigraphy and finer classification of you | BMC Bioinformatics (2019) | `10.1186/s12859-019-3023-y` | 25 | Evolutionary trends in the emergence of skele (входная статья) |
| 21 | Most genetic roots of fungal and animal aging are hundreds of millions | GeroScience (2024) | `10.1007/s11357-024-01234-9` | 5 | Evolutionary trends in the emergence of skele (входная статья) |
| 22 | <tt>phylostratr</tt>
                    : a framework for phylostrati | Bioinformatics (2019) | `10.1093/bioinformatics/btz171` | 60 | Evolutionary trends in the emergence of skele (входная статья) |
| 23 | A new communication model for procedure-oriented health care professio | The International Journal of Whole Person Care (2024) | `10.26443/ijwpc.v11i1.392` | 0 | Bridging Interpretation and Automation: A Bib (входная статья) |
| 24 | Going qual in: Towards methodologically inclusive data work in academi | IASSIST Quarterly (2022) | `10.29173/iq1022` | 2 | Bridging Interpretation and Automation: A Bib (входная статья) |
| 25 | Assessing the impact of the pandemic on fibromyalgia patients requires | Clinical and Experimental Rheumatology (2025) | `10.55563/clinexprheumatol/tffim2` | 0 | Bridging Interpretation and Automation: A Bib (входная статья) |
| 26 | Phenomenology of Obsessive-Compulsive Disorder: A Methodologically Str | Psychopathology (2019) | `10.1159/000501165` | 17 | Bridging Interpretation and Automation: A Bib (входная статья) |
| 27 | Ethics Committees and Ethical Considerations:What Works Methodological | Knowledge Cultures (2025) | `10.22381/kc13220255` | 0 | Bridging Interpretation and Automation: A Bib (входная статья) |
| 28 | Methodologically and Psychological Aspects in the Gymnastics Training | World Journal of Educational Research (2023) | `10.22158/wjer.v10n1p21` | 0 | Bridging Interpretation and Automation: A Bib (входная статья) |

_Интернет-подобное даёт независимые якоря/контекст к входам; ⚠️ шумные/удалённые работы из авто-пула не являются подтверждением (Aletheia)._

**Оговорки (Aletheia):** заполнить по каждому источнику — подтверждено/не подтверждено/не проверено.
<!-- маршрут: Services/argus-pre; записано 2027-01-01 -->
