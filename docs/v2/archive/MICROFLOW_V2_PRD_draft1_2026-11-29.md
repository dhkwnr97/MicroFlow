# MicroFlow v2 — PRD 및 단계별 실행 계획 (branch `version2`)

| 항목 | 값 |
|---|---|
| 문서 ID | MF-V2-PRD |
| 문서 버전 | v2.0-plan.1 (Draft, 전문가 협의회(expert council) 검토 전) |
| 작성일 | 2026-11-29 |
| 대상 repo | `https://github.com/dhkwnr97/MicroFlow` (private), 로컬 `F:\Claude_cw\MicroFlow` |
| 기준 commit | `main` @ `068c604` ("docs: README.md fix"), 상위 `3ff3bdc MicroFlow_v1.0.0_20260706` |
| 동봉 문서 | `docs/v2/INPUT_SPEC_v2.md` (processed input 규격, LLM 변환용), `docs/v2/verify_v2_identities.py` (수학 항등식 수치 검증 스크립트) |
| 독자 | (1) 이 문서만 받은 LLM 실행자(executor), (2) 연구자 Han, (3) 협의회 agent |

---

## 0. 이 문서 사용법 (LLM 실행자용 규약)

### 0.1 읽는 순서
1. §1 요약 → §3 v1 감사(audit) → §4 제품 정의 → §5/§6/§7 세 기둥(pillar) → §8 협의회 → §10 로드맵(roadmap) 순서로 읽는다.
2. 작업은 반드시 §10의 Task ID(`T<phase>.<n>`) 단위로 수행하고, 각 Task의 DoD(Definition of Done)를 만족해야 다음 Task로 넘어간다.
3. 사용자 결정이 필요한 항목은 §13 (`D-xx`)에 있다. 결정이 없으면 "기본값(default)"으로 진행하고, 그 사실을 ADR(Architecture Decision Record)에 기록한다.

### 0.2 표기 규약
| 표기 | 의미 |
|---|---|
| MUST / SHOULD / MAY | RFC 2119 의미 그대로 (반드시 / 권장 / 선택) |
| `[MEASURED]` | 2026-11-29 세션에서 로컬 파일을 직접 읽어 계산한 값 (재현 방법은 부록 C) |
| `[NEEDS CHECK]` | 작성자 확신도 < 80%. 실행 전 확인 필수 |
| `A-xx` / `U-xx` / `E-xx` / `T-x.y` / `G-x` / `D-xx` | 감사 항목 / 활용 사례(use case) / 추정량(estimator) / 작업 / 관문(gate) / 결정 |
| `(not read in full)` | 참고문헌 중 전문(full text)을 읽지 않고 초록·문서 일부만 확인한 것 |

### 0.3 불변 규칙 (v1에서 계승, v2에서도 MUST)
1. `microflow_data/raw/**`는 불변(immutable). 변환 결과는 `microflow_data/processed/<dataset_id>/`에만 쓴다.
2. git: 자동 commit 금지. `git add` → `git diff --stat` 제시 → 사용자 승인 후 commit. push도 사용자 승인 후.
3. 라이브러리 API를 쓰는 코드는 작성 전에 Context7로 최신 문서를 확인한다 (예: scikit-bio `/websites/scikit_bio`, pandera `/unionai-oss/pandera`). Context7에 없는 패키지(예: DEBIAS-M)는 공식 문서 사이트를 확인한다.
4. 입력 데이터는 공개 접근(public access) 데이터만 사용한다. 비용 지불 데이터, 통제 접근(controlled access; EGA, dbGaP 등) 데이터는 사용하지 않는다.
5. 수학·통계 구현은 §7의 항등식 테스트를 통과하기 전에는 결과 보고에 쓰지 않는다.
6. 실행 환경: Windows (Ryzen 3600, RAM 32 GB, RTX 2070 Super 8 GB), Python은 `uv`, R은 conda env `Microflow_env` (cMD pull 전용).

---

## 1. 요약 (Executive summary)

**v2 목표 (1문장)**: MicroFlow를 "건강 대조군 vs 질병 이분법의 per-edge flow 계산기"에서, **공개 microbiome 데이터만으로 연속형·순서형·쌍대(paired) 숙주 표현형(host phenotype)에 대해 계통수 수준의 수송(transport) 신호를 공변량 보정·연구(study) 층화·정확한 분해(exact decomposition)와 보정된(calibrated) 대규모 추론으로 산출하는 도구**로 고도화한다.

| 기둥(pillar) | v1 상태 | v2 목표 |
|---|---|---|
| Output (생물학적 기여) | IBD, CRC 이분 비교(case vs control). 정준 생물학(canonical biology) 재현 | CRC 연속체(정상→선종(adenoma)→병기 I–IV), BMI, 배변 굳기(Bristol stool scale), 대변 대사체(fecal metabolite), dysbiosis 거리 등 **비이분형 표현형**의 계통 수송 지도 |
| Input (데이터) | 출처별로 서로 다른 processed 형식(long/wide, json/toml, 열 이름 불일치), 표현형 열 다수 탈락 | `INPUT_SPEC_v2.md` 단일 규격 + 자동 검증기(validator) + LLM 변환 절차 + 결정론적 taxonomy crosswalk |
| Tool (수학·통계) | 풀링 평균(pooled mean) 차이, 999회 순열, 전체 edge BH, 이름 문자열 매칭 | 수송 회귀(transport regression) 추정량 계열 E-1~E-8, 해석적 순열 모멘트(analytic permutation moments), 계층/요약 다중성 처리, 메타분석, LCA 배치(placement), 희소 행렬 연산 |

**v1 감사에서 발견된 핵심 문제 (상세는 §3)**
1. **신규성(novelty) 위험**: per-edge 순질량차 $f_e$는 Evans & Matsen (2012)의 KR(Kantorovich–Rubinstein) 닫힌형식의 피적분 함수이며, pplacer/guppy `kr_heat` heat tree와 edge PCA(Matsen & Evans 2013)에서 이미 사용·시각화되었다. v2의 신규성은 $f_e$ 자체가 아니라 그 위의 **추정·추론 계층**이어야 한다.
2. **계통수 배치 손실**: NCBI 종명→GTDB 종명 문자열 매칭 때문에 GMrepo shotgun 표본의 **질량 기준 배치율(placed mass fraction) 중앙값 0.717, 하위 10% 0.407** `[MEASURED]`. 손실은 *Blautia_A wexlerae*, *Roseburia rectalis*(= NCBI *Agathobacter rectalis*), *Ruminococcoides bromii*, *Prevotella copri_*\* 등 핵심 장내 공생균에 집중된다(비무작위 손실).
3. **교란(confounding)**: IBD 다중연구 집합 14,406 표본 중 13,656개(94.8%)가 `gmrepo_mgx` 한 층(stratum)으로 처리되었는데, GMrepo shotgun IBD/대조 프로젝트 134개 중 **환자와 대조를 함께 가진 프로젝트는 11개(표본 2,868/16,204)** 뿐 `[MEASURED]`. 즉 "층 내 순열"이 실제로는 프로젝트 간 비교를 통제하지 못한다.
4. **추론 해상도**: 999회 순열 → 최소 $p=0.001$. IBD 2,730 edge 중 619개, CRC 690 edge 중 103개가 하한에 붙어 있다 `[MEASURED]`. 게다가 중첩된 edge 전체에 BH를 적용해 IBD 801개(29.3%), CRC 181개(26.2%)가 "유의"로 나와 해석 단위가 불명확하다.
5. **명칭·문서 불일치**: 배포 코드의 "DEBIAS-M"은 Austin et al. (2025)의 DEBIAS-M이 아니라 비지도(unsupervised) 코호트별 로그평균 중심화(cohort log-mean centering)이다. README/원고의 서술과 다르므로 심사에서 지적될 위험이 크다.

**v2 학술 기여(제안, 1문장)**: "계통수 위 수송 회귀(phylogenetic transport regression) — 이분·연속·순서·쌍대 설계를 하나의 선형 추정량 계열로 통일하고, 모든 추정치가 tree-Wasserstein 거리를 정확히 분해하며 질량 보존을 만족함을 증명·검증한 뒤, 공개 데이터의 비이분형 숙주 표현형에 적용한다." 이 주장은 §7.11의 선행연구 검색과 §8 협의회 검토를 통과해야 원고에 쓸 수 있다.

---

## 2. v1 현황 (사실 기반)

| 구분 | 내용 | 근거 |
|---|---|---|
| 코드 | `src/microflow/engine/{tree,transport,distance,biomarkers,ingest,gromov,clade_labels}.py`, `features/philr.py`, `downstream/{conformal,mondrian,weighted,loco,...}.py`, `preprocessing/debias_m.py`, MCP 서버 `mcp_servers/*` | 로컬 repo |
| 계통수 | GTDB **r232** (VERSION.txt: "Released Apr 15, 2026"), bac120 tree 189,801 tips; 종 라벨 tree `processed/gtdb_tree/gtdb_bac120_species.nwk` | `[MEASURED]`  v2 주 release는 r220으로 변경(D-02) |
| IBD 결과 | 6 studies, 14,406 samples, LOCO macro AUROC 0.789 (AutoGluon) / 0.702 (RF), AUPRC 0.729 | `intfiles/results_ibd_crc_summary.md` (v1 기록) |
| CRC 결과 | 7 cMD studies, 1,146 samples, LOCO macro AUROC 0.793 (AG) ≈ 0.795 (RF), AUPRC 0.814 | 같은 파일 |
| PERMANOVA | CRC Disease $R^2=0.0119$ (n=1,146), IBD Disease $R^2=0.0136$ (n=1,500 부분표본), 모두 $p=0.001$(=999회 하한), 층화 없음 | `runs/*_pilot/permanova.json` `[MEASURED]` |
| transport_flow | CRC 690 edges, $\sum_e w_e = 0.1734$, 상위 20 edge가 $W_1$의 67.5%; IBD 2,730 edges, 상위 20 edge가 56.1% | `runs/*_pilot/transport_flow.parquet` `[MEASURED]` |

---

## 3. v1 감사(audit) 결과

심각도(severity): **C**ritical(결론을 바꿀 수 있음) / **H**igh(심사 지적 확실) / **M**edium / **L**ow.

| ID | 심각도 | 영역 | 발견 내용 | 근거 | v2 조치 (Task) |
|---|---|---|---|---|---|
| A-01 | C | 신규성 | $f_e=P(\Gamma(e))-Q(\Gamma(e))$는 KR/weighted UniFrac 닫힌형식의 피적분 함수(Evans & Matsen 2012)이고, guppy `kr_heat`가 "KR 거리의 earth-mover 해석에서 최적 질량 이동"을 edge별로 그리며, edge PCA는 각 내부 edge 양쪽 질량 비율 차이로 자료 행렬을 만든다(Matsen & Evans 2013). v1 원고의 "not commoditized" 주장은 성립하지 않는다 | pplacer 문서, PMC3594297 | 신규성 주장을 E-2/E-3/E-5로 이동, 선행연구 표 §7.11 (T0.5) |
| A-02 | C | 입력/계통 | 이름 문자열 매칭(`canonical_species` + 일부 동의어 표)으로 NCBI/MetaPhlAn 종명을 GTDB 종명에 대응. GTDB는 속 접미사(`Blautia_A`), 종 분할(`Prevotella copri_B/_C/_K/_U`…), 속 재배치(`Roseburia rectalis`, `Ruminococcoides bromii`, `Mediterraneibacter gnavus`, `Phocaeicola vulgatus`)를 사용 → 체계적 손실. GMrepo shotgun 13,662 표본 배치 질량 비율 중앙값 0.717 (p10 0.407, p90 0.938). 미배치 상위: *Segatella copri*, *Agathobacter rectalis*, *Blautia wexlerae*, *Ruminococcus bromii* | `alignment/placement_qc_per_sample.tsv`, `unplaced_feature_summary.tsv`, `bac120_taxonomy_r232.tsv` `[MEASURED]` | genome 기반 crosswalk + LCA 배치 + 질량 기준 QC (T1.3, T1.4) |
| A-03 | C | 통계/교란 | IBD 집합에서 `gmrepo_mgx`(13,656/14,406)를 한 층으로 취급. GMrepo shotgun IBD/대조 프로젝트 134개 중 환자+대조 공존 프로젝트 11개, 해당 표본 2,868/16,204 (17.7%) | `gmrepo_microflow_ibd_control_mapping.tsv` `[MEASURED]` | 층 = `project_id`(BioProject). 단일 라벨 프로젝트는 추론에서 가중치 0 (E-1), 예측에서는 명시적 caveat (T3.6) |
| A-04 | H | 통계 | 효과 추정치가 **풀링 평균 차이**: 층별 사례 비율이 다르면 층 효과가 섞인 값이 순위(ranking)를 결정. 층 내 순열 검정 자체는 타당(교환가능성 하 정확)하지만 귀무분포 중심이 0이 아니어서 검정력이 낮다. CRC는 층별 사례 비율 0.43–0.58로 균형 → 풀링 vs 층화 상관 $r=0.993$, 상위 50종 부호 불일치 0; IBD는 0.16–0.79로 불균형 | CRC 표 재계산, IBD metadata `[MEASURED]` | E-1 층화 추정량(CMH 가중) 기본값화 (T2.2) |
| A-05 | H | 추론 | `n_perm=999` → $p_{\min}=0.001$. IBD 619/2,730, CRC 103/690 edge가 하한 동률. $m$개 검정에서 BH가 단일 가설을 기각하려면 $1/(B+1)\le q/m$, 즉 $B\ge m/q-1$ (IBD $m=2{,}730$, $q=0.05$ → $B\ge 54{,}599$) | `transport_flow.parquet` `[MEASURED]` | 해석적 순열 모멘트 + 순차 Monte Carlo + GPD 꼬리 (T2.6) |
| A-06 | H | 다중성 | 중첩(nested) edge 전부(내부+말단)를 BH로 검정: 종 하나의 신호가 뿌리까지 모든 조상 edge에 전파되어 "유의 edge" 수가 부풀려짐(IBD 29.3%, CRC 26.2%). v6_03 §2.4의 "수송 관점이 다중성 부담을 줄인다"는 서술은 구현과 반대(검정 수 ≈ $2m-2$). 양측 검정의 중첩 통계량에서 BH의 PRDS 조건은 보장되지 않음 | 위 파일 | BH(주) + BY(민감도) + 계층 대안(treeclimbR/Yekutieli) + "최대 응집 유의 clade(MCSC)" 요약 (T2.7) |
| A-07 | M | 해석 | 순위 기준 $w_e=b_e\lvert f_e\rvert$는 긴 가지(long branch)를 선호. CRC 1위 edge(*Coprobacter*/*Barnesiella* 64종 clade)는 $f_e=0.0501$, $b_e\approx0.795$, 단독으로 $W_1$의 23.0% | `[MEASURED]` | $w_e$(거리 기여)와 $z_e$(증거 강도)를 분리 보고, 가지 길이 민감도 (T2.2) |
| A-08 | H | 명칭/배치효과 | `preprocessing/debias_m.py`의 배포 구현은 `closed_form_log_center`: 코호트별 로그평균 프로파일을 훈련 참조로 맞추는 비지도 중심화. DEBIAS-M(Austin 2025)이 아님. 불균형 설계에서 중심화는 집단 차이를 감쇠·왜곡할 수 있음(Nygaard 2015/2016). 0 값에 pseudocount $10^{-6}$ 후 재정규화로 부재 분류군에 생기는 질량은 CRC에서 표본 중앙값 < 0.1%, 최대 < 0.5%로 작음 | 코드 열람, CRC 재현 계산 `[MEASURED]` | 이름 변경(`cohort_log_center`), 추론 경로에서 사용 금지, 실제 `debiasm` 패키지는 예측 fold 내부에서만 (T2.10) |
| A-09 | M | 입력 | processed 일부가 상대풍부도를 `int(round(rel×scale))`로 가짜 count화: `hmp2_v1` scale=1,000(상대풍부도 < $5\times10^{-4}$ 소실), `gmrepo_v1` scale=100,000 → **데이터셋마다 다른 검출한계** = 인공적 배치효과 | `manifest.toml` `[MEASURED]` | 규격상 금지(INPUT_SPEC §4) (T1.6) |
| A-10 | M | 입력 | 계급(rank) 혼합: `hmp2_v1`은 속(genus) 말단, GMrepo `species_abundance.txt`는 genus/species 행 혼재, MetaPhlAn 표는 모든 계급의 누적 행 포함 | 파일 열람 `[MEASURED]` | rank purity 검증 규칙 (INPUT_SPEC V-010) |
| A-11 | M | 출력 | GTDB 내부 노드 라벨(`"90.0"`, `"100:f__Bacteroidaceae"` = bootstrap support:taxon)이 clade 이름으로 출력됨(IBD pilot) | IBD `transport_flow.parquet` `[MEASURED]` | 라벨 파서: support와 taxon 분리, support를 edge QC로 보고 (T2.5) |
| A-12 | M | 문서 수식 | (i) README Eq.8 BH 식 $q_{(k)}=\min_{m\ge k}\frac{m}{\mathrm{rank}(m)}p_{(m)}$은 오류(코드는 정상). 정식: $q_{(k)}=\min_{j\ge k}\frac{M}{j}p_{(j)}$, $M$=검정 수. (ii) v6_03 §2.2: generalized UniFrac $d^{(1)}$은 분모 $\sum_e b_e(p_e+q_e)$로 **정규화된** weighted UniFrac이므로 $W_1$과 같지 않음(분자만 $W_1$). (iii) README "199,923 tips": 199,923은 `sp_clusters_r232.tsv`의 종 cluster 수(세균+고세균으로 추정 `[NEEDS CHECK]`), bac120 tree tip은 189,801 | 문서·파일 대조 `[MEASURED]` | 문서 정정 (T0.3) |
| A-13 | M | 통계 | PERMANOVA가 층화 없음, 공변량 없음, 분산 동질성(PERMDISP) 점검 없음 | `run_ibd_pilot.py` | strata=study 순열, marginal term, PERMDISP (T2.9) |
| A-14 | M | 계산 | `PhyloTree.edge_masses`가 노드별 Python 루프, `tree_wasserstein_matrix`가 $O(n^2\lvert E\rvert)$ 이중 Python 루프 → $10^4$ 표본 규모 불가 | 코드 | 희소 사건행렬(sparse incidence matrix) + 벡터화 (T2.1, T2.9) |
| A-15 | L | 검증 | "root-children 보존" 검사는 입력 closure 검사로부터 자동으로 성립(동어반복). 독립 오라클은 scikit-bio weighted_unifrac뿐 | `tests/test_*` | LP 최적수송 오라클(POT `emd2`) + 귀무 보정(null calibration) 시뮬레이션 (T2.11) |
| A-16 | H | 데이터 | processed metadata가 raw cMD의 BMI(CRC 1,128/1,146 비결측), 연령, 성별, 흡연, `ajcc`(445), `tnm`(232) 등을 버림. CRC pull은 선종(adenoma) 표본을 제외 | raw/processed 대조 `[MEASURED]` | cMD 재수집(re-pull), 전 표현형 보존 (T1.5) |
| A-17 | M | 16S | HMC feature table은 Greengenes2 **2022.10** cref99, 로컬 GG2 tree는 **2024.09** → ID 호환성 미확인 `[NEEDS CHECK]` | 파일명 | 호환성 검사, 불일치 시 2022.10 tree 사용 (T1.7) |
| A-18 | M | 입력 | processed 형식 불일치: long vs wide, `manifest.json` vs `.toml`, `country`/`Country`, `Cohort`가 어떤 집합에서는 study, 어떤 집합에서는 country | 파일 열람 `[MEASURED]` | 단일 규격 INPUT_SPEC v2 (T1.1–T1.6) |

**감사 결론**: v1의 수학적 핵심 항등식(닫힌형식 = weighted UniFrac = $W_1$)과 엔진 구현 자체는 맞다(§7.1에서 LP 오라클로 재확인). 문제는 (a) 신규성 위치, (b) 입력의 계통 배치, (c) 연구 간 교란, (d) 대규모 다중 추론의 보정이다. v2는 이 넷을 해결하는 것이 1순위이며, 새 생물학 응용은 그 위에서만 의미가 있다.

---

## 4. 제품 정의 (Product definition)

### 4.1 문제 정의
공개 microbiome 자료 대부분은 질병 이분 비교로 쓰이지만, 실제 metadata에는 BMI, 연령, 병기(stage), 배변 굳기, 대사체, 반복측정 등 **연속·순서·쌍대 정보**가 풍부하다. 이 정보를 계통수 수준에서, 연구 간 교란을 통제하면서, 결과가 하나의 거리($W_1$)로 정확히 분해되도록 분석하는 도구가 없다(§7.11 선행연구 대조 후 확정).

### 4.2 사용자
| 사용자 | 필요 |
|---|---|
| 계산생물학 연구자(1차) | 공개 데이터를 넣으면 "어떤 계통이, 어느 방향으로, 표현형 1단위당 얼마나" 이동하는지와 그 불확실성 |
| 임상·생물학 연구자 | 해석 가능한 clade 목록, 재현성(연구 간 일치도), 인과 주장 금지 안내 |
| LLM agent (MCP) | 표준 입력 규격, 결정론적 도구 호출, 구조화 출력 |

### 4.3 목표(Goals)와 비목표(Non-goals)
| ID | Goals | ID | Non-goals |
|---|---|---|---|
| G1 | 이분·연속·순서·쌍대 표현형의 계통 수송 추정과 보정된 추론 | NG1 | 최고 예측 정확도(SOTA accuracy) 주장 |
| G2 | 연구 층화 + 공변량 보정, 정확한 $W_1$ 분해 유지 | NG2 | 인과 효과(causal effect) 주장 |
| G3 | 공개 raw 데이터를 LLM이 규격대로 변환하고 검증기가 자동 판정 | NG3 | 유료·통제접근 데이터 |
| G4 | $n\approx 1.5\times10^4$, 종 $\approx 3\times10^3$ 규모를 개인 PC에서 처리 | NG4 | raw FASTQ 재프로파일링을 기본 경로로 하는 것 (선택 경로로만) |
| G5 | 협의회 검토를 거친 수학·통계 결정의 문서화(ADR) | NG5 | 장 신경계(ENS) 건강·혈장 호르몬을 직접 예측한다는 주장(공개 정답 라벨 부재, §5.4) |

### 4.4 입력 → 도구 → 출력 계약
| 단계 | 내용 |
|---|---|
| Input | `processed/<dataset_id>/` 번들: `abundance.parquet`, `features.tsv`, `samples.tsv`, `phenotype_dictionary.tsv`, `manifest.json`, `CONVERSION_NOTES.md` (+ 검증기가 만드는 `qc_report.json`). 규격은 `INPUT_SPEC_v2.md` |
| Tool | `microflow validate-input` → `microflow map-taxonomy` → `microflow transport fit --design {binary,continuous,ordinal,paired} --phenotype <col> --strata study_id/project_id --covariates ...` → `microflow transport infer` → (선택) `microflow predict` |
| Output | edge 표(`transport_edges.parquet`: $\hat\beta_e$, SE, $z_e$, $p_e$, $q_e$, CI, $w_e$, coherence $C_v$, rank 구간, 연구별 추정·이질성), 요약(`transport_summary.json`: 수송 속도 $\hat\kappa$, 경로 길이·단조성 $M$, 깊이 프로파일), 그림, Analyst 보고서 |

### 4.5 성공 지표 (KPI)
| KPI | 목표 |
|---|---|
| 입력 변환 | P0 원천(source) 100%가 검증기 오류 0으로 통과; LLM 변환 1–2회 반복 내 통과율 ≥ 90% |
| 계통 배치 | shotgun 번들 질량 기준 배치율 중앙값 ≥ 0.95 (원천 고유 tree 사용 시 1.0) |
| 1종 오류 | 귀무 시뮬레이션 1,000회 이상에서 $\alpha=0.05$일 때 경험적 기각률 ∈ [0.04, 0.06] (이분/연속/순서/쌍대 × 층 불균형 시나리오) |
| FDR | BH 목표 $q=0.05$에서 경험적 FDR ≤ 0.06 |
| 계산 | $n=15{,}000$, 종 3,000, 공변량 3개 수송 회귀 + 해석적 추론이 Ryzen 3600 / 32 GB에서 10분 이내 |
| 생물학 | U-00 공통 흐름의 사전 고정 clade가 질병당 연구 ≥ 5개에서 부호 일치(부호 검정 p < 0.05) + 종 수준 구강 점수 대비 증분 가치(ADR-001 P01-A3); U-01은 사전등록 2차 결과로 보고 (§10 G2-v2) |

---

## 5. 기둥 1 — Output: 생물학적 학술 기여 (건강/질병 이분법을 넘어서)

### 5.1 원칙
1. **추정 대상(estimand)을 먼저 정의**한다: "표현형 1단위 증가에 따른 clade 질량 변화(연구 고정효과·공변량 보정)" 같은 형식.
2. **이미 알려진 기준점(anchor)** 을 재현하는 것으로 도구 타당성을 보이고, 그 위에서 **새로운 형태의 결과**(연속 수송 속도, 단조성, 응집/교체)를 제시한다.
3. 상대풍부도(relative abundance) 자료의 결과는 "상대적 질량 이동"이다. 절대량(absolute load) 변화로 해석하지 않는다(Vandeputte 2017).
4. 연관(association)만 주장한다. "개입 설계 목표(design target)"는 가설 생성으로만 표현한다.

### 5.2 활용 사례 목록 (Use-case catalog)
| ID | 질문 | 공개 데이터 (로컬 보유 여부) | 설계 / 추정량 | 기준점(anchor) | 우선순위 |
|---|---|---|---|---|---|
| U-01 | 정상 → 선종(adenoma, polyp) → 병기 0 → I/II → III/IV로 가는 CRC 연속체에서 **어느 계통이 언제(초기/후기) 움직이는가**, 그리고 선종 위험 예측 | Borenstein `YACHIDA_CRC_2019` (n=347: Healthy 127, MP 40, Stage_0 27, Stage_I_II 69, Stage_III_IV 54, HS 30; 대사체 포함, 로컬) `[MEASURED]`; `KIM_ADENOMAS_2020` (Control 102, Adenoma 102, Carcinoma 36; 속 수준, 로컬); cMD 선종 포함 연구 재수집(ZellerG_2014 선종 42, FengQ_2015 선종 47, HanniganGD_2017 등 `[NEEDS CHECK]` 목록); cMD CRC 사례의 `ajcc`(445)/`tnm`(232) 병기 `[MEASURED]`; HMC tags `hx_of_polyps`(약 900), `adenoma_detected_during_colonocsopy`(약 262) `[MEASURED]` | E-3 순서형 수송 경로(ordinal transport path), 단조성 $M$, edge별 첫 유의 단계; E-1 선종 vs 대조; 예측: 선종 vs 대조 LOSO + conformal | Yachida 2019: 병기별로 다른 미생물·대사체 표현형, 일부 종은 초기 단계(다발성 용종/병기 0)에서만 증가 `[NEEDS CHECK]` (not read in full); CRC에서 *Fusobacterium nucleatum* 등 구강 유래 병원공생균 증가(Wirbel 2019, Thomas 2019; 병기별 양상은 `[NEEDS CHECK]`) (not read in full) | **P0** |
| U-02 | **BMI(비만도)** 와 심대사 지표에 따라 계통 질량이 어떻게 연속적으로 이동하는가 (질병 없는 성인 중심) | cMD BMI(로컬 CRC 1,128, IBD 400 비결측) + cMD3 건강 성인 연구 재수집 `[NEEDS CHECK]` 목록(예: SchirmerM_2016 로컬, AsnicarF_2021 PREDICT 1); Borenstein POYET(BMI, 허리둘레, 혈압), MARS, WANG, YACHIDA; HMC tags `host_body_mass_index`(9,647행), `body_mass_index`(8,332행) `[MEASURED]` | E-2 연속 수송 회귀, 수송 속도 $\hat\kappa$ ($W_1$/BMI 1단위), 연구 고정효과, 공변량(연령·성별), §7.5 메타분석 이질성, E-5 응집/교체 | *Christensenellaceae*는 마른 체형과 연관·유전성(Goodrich 2014) (not read in full); cMD3 메타분석의 BMI 연관(Manghi 2025) (not read in full) | **P0** |
| U-03 | 연령(영아 성숙, 노화)에 따른 수송 경로 | cMD KosticAD_2015(로컬), Borenstein HE_INFANTS(기저·4개월·12개월 계열), HMC 장수인 프로젝트 PRJDB11894(16S) | E-3(연령 구간) / E-2(연속), 반복측정은 피험자 군집 | 영아기 Bifidobacterium 우세 → 성인형 전환(일반 지식, 협의회 확인) | P2 |
| U-04 | **배변 굳기(Bristol stool scale)·배변 빈도** — 장 운동성(장 신경계 관련 대리지표)에 따른 계통 이동 | Borenstein POYET `Usual_BristolStool_scale`, `BowelMovement_Day` (n=164) `[MEASURED]`; HMC tags `stool_consistency`(4,093행) `[MEASURED]`; MARS IBS-C/IBS-D/건강 (444 표본, 종 수준, 종단) | E-2(Bristol 점수 연속/순서), E-1(IBS-C vs IBS-D), E-4(종단) | 배변 굳기는 장내미생물 풍부도·조성·enterotype과 강하게 연관(Vandeputte 2015), 인구집단 수준 주요 공변량(Falony 2016) (모두 not read in full) | P1 |
| U-05 | **대변 대사체(SCFA, 2차 담즙산, 트립토판/인돌 계열 등)** 수준과 계통 수송의 관계 = 장 호르몬·장-뇌 축의 화학적 대리지표 | Borenstein 14개 데이터셋 전체(로컬; 2,900 표본/1,849 피험자) | E-2(대사체 농도를 표현형으로), 연구 간 메타분석 | Muller 2022 자원의 미생물–대사체 메타분석(Muller 2021) (not read in full) | P1 |
| U-06 | 노출·개입(커피 중단·재도입, 항생제) 전후 피험자 내 수송 | 커피: Boscaini 2026 (n=62; Zenodo 계수표 10.5281/zenodo.18661295, metadata 10.5281/zenodo.18348935, ENA PRJEB108545; 프로젝트 문서) `[NEEDS CHECK 프로파일러]`; cMD `antibiotics_current_use` | E-4 쌍대 수송 + 부호 뒤집기(sign-flip) 순열, 이중차분(difference-in-differences) | 원 논문 결과와의 일치 | P2 |
| U-07 | v1 질병(IBD, CRC)을 v2 추정량으로 재분석 (연속성·정정) | 기존 + 프로젝트 층화 | E-1/E-7, §7.5 메타분석 | v1 정준 결과(IBD *Bacteroidaceae*↑, SCFA 생산균↓; CRC 구강 병원공생균↑) | P1 |
| U-08 | 표본별 **연속 dysbiosis 점수**: 건강 참조 표본까지의 $W_1$ 중앙값 | HMP2 `dysbiosis_scores.tsv`(로컬, 검증 기준), cMD 건강 대조 | E-8, 기존 Bray–Curtis 기반 점수(Lloyd-Price 2019)와 상관·임상 표현형 예측 비교; GMWI2와 비교 | Lloyd-Price 2019 정의(비IBD 참조 표본까지 Bray–Curtis 중앙값) (not read in full) | P1 |

### 5.3 우선 활용 사례 상세

#### U-00 질병 간 공통 vs 질병 특이 계통 수송 (P0, **원고 헤드라인**, ADR-001)
- **결정 근거**: 협의회 4인 독립 채점에서 모두 1위(칸별 중앙값 합계 25.5/30; 2위 H1 17). 측정값: cMD CRC에서 CRC partial R² 0.0108 vs BMI 0.0007 vs 연구 0.2155; CRC LOSO AUROC 0.784; BMI LOSO R² −0.12 (ADR-001 §2).
- **생물학적 명제(검정할 가설)**: CRC·IBD 등 여러 질병의 장내 수송은 (a) 소수의 깊은 구강 유래 clade로의 질량 유입과 부티르산 생성·7α-탈수산화 Clostridia clade의 질량 감소로 이루어진 **공통 성분**과 (b) 질병 특이 잔차로 분해된다. 공통 성분은 종 수준 구강 점수(Manghi 2025)로 환원되지 않고, 대사체가 있는 코호트에서 2차 담즙산 감소와 함께 움직인다.
- **추정량**:
  1. 질병 $d$마다 연구 내 CMH 가중 흐름 $\hat f^{(d)}$ (E-1, 공변량 보정 E-7). 연구 간 대비 금지.
  2. 공통 흐름 $g^{\mathrm{LP}}=\arg\min_{g\in\mathcal F}\sum_d\lVert \hat f^{(d)}-g\rVert_{KR}$, $\mathcal F$ = 유효 흐름 공간(질량 보존). LP로 정확히 풀이. 빠른 근사 $g^{\mathrm{med}}_e=\mathrm{median}_d\hat f^{(d)}_e$ (질병 수가 짝수면 절댓값 최소 원소 = 부호 일치 공통 핵). 근거와 정정: ADR-001 §9.
  3. 질병 특이 잔차 $r^{(d)}=\hat f^{(d)}-g$; 공통 비율 $\lVert g\rVert_{KR}/\lVert \hat f^{(d)}\rVert_{KR}$ (합이 1이 되는 분해가 아님).
  4. clade 응집도(E-5), maximal coherent significant clades, treeclimbR.
- **데이터(발견)**: cMD 한 버전, 환자·대조를 함께 가진 연구만. 질병 후보와 연구 수는 `[NEEDS CHECK: 로컬 cMD 버전 대조]`: CRC(로컬 7, cMD 전체 약 11), IBD(NielsenHB_2014, HallAB_2017, IjazUZ_2017, HMP_2019_ibdmdb 1인 1표본), 간경변 QinN_2014, T2D QinJ_2012·KarlssonFH_2013, ACVD JieZ_2017, 고혈압 LiJ_2017, 조현병 ZhuF_2020. 주분석 포함 기준: 질병당 연구 ≥ 3개; 연구 1–2개 질병은 탐색 행. **질병 집합은 분석 전에 사전등록**.
- **데이터(재현)**: GMrepo 혼합 프로젝트 11개(IBD), HMP2. 발견 자료와 합치지 않음.
- **기전 분석(H7)**: Yachida(CRC)·Franzosa(IBD) 대사체에서 표본별 공통 수송 점수 $s_i=\langle \delta_i, g\rangle_{KR}$ 류 투영과 deoxycholate 등 2차 담즙산의 연관 `[NEEDS CHECK 점수 정의 — 협의회 R2]`.
- **필수 분석**: ADR-001 §8 P01-A1~A8 (잡음 하한 보정, 연구 내 대비, 구강 점수 정면 비교, 사전 고정 clade 부호 검정, 순열 ≥ $10^4$, MMUPHin+MaAsLin2·SIAMCAT 벤치마크, 프로파일러 고정, PPI·항생제·Bristol 민감도).
- **실패 시**: $f_e$가 구강 점수에 더하는 정보가 없으면(P01-A3) 생물학 주장을 내리고 "방법 + 재현" 원고로 축소한다(헤드라인 교체 불필요; 결과는 그대로 보고).

#### U-01 CRC 연속체 (P0 → **사전등록 2차 분석**, ADR-001)
- **강등 이유**: 병기 partial R² 0.0051(p=0.05), Yachida 경로 0.0043(p=0.06); 1-df 추세 검정력 약 32%(n=445); 80%에는 약 1,570명(α=0.05) 필요. Yachida 2019가 병기별 분류군을 이미 보고. 후기 병기 변화의 역인과 가능성. 단조성 $M$이 알려진 기울기를 회복하는지 보이는 검증 그림 1개로 쓰고, 무효 결과와 동등성 한계(equivalence bound)도 보고한다. $\hat M$은 cross-fitting과 순열 귀무로 편향 보정(ADR-001 P01-A1).
- **질문**: (a) 어떤 clade가 선종 단계에서 이미 이동하는가(초기 신호), (b) 어떤 clade가 병기를 따라 단조적으로 증가/감소하는가(진행 신호), (c) 일시적으로만 움직였다가 돌아오는 clade(비단조, transient)는 무엇인가.
- **데이터 조립**: `crc_continuum` 순서형 변수 = `control < adenoma < stage_0 < stage_I_II < stage_III_IV` (INPUT_SPEC §5.4 매핑). Yachida `HS`(수술 이력)는 순서에서 제외하고 별도 분석.
- **분석 순서**: (1) E-1로 단계별 대조 대비 흐름, (2) E-3로 경로 길이 $L$, 끝점 거리 $D$, 단조성 $M=D/L$, edge별 $M_e$와 첫 유의 단계, (3) 연구가 여럿이면 층 = `study_id`, (4) 독립 연구 재현: Yachida(일본) vs cMD 선종 연구(유럽·북미) 부호 일치, (5) 선종 vs 대조 예측(LOSO, conformal; §7.8).
- **사전 주의**: 선종-대조 분류는 CRC-대조보다 훨씬 어렵다는 보고가 있다 `[NEEDS CHECK 정량]`. 예측보다 "초기 이동 계통"의 재현성을 주 결과로 둔다.
- **산출물**: 단계×edge 흐름 히트맵(계통수 정렬), 단조성 분포, 초기/진행/일시 clade 목록(각 clade의 GTDB 이름, 하위 속, 연구별 부호).

#### U-02 BMI 수송 회귀 (P0 → **보정·음성 대조 행**, ADR-001)
- **강등 이유(측정)**: cMD CRC에서 BMI partial R² 0.0007(W1, p=0.30), 대조군만 0.0013(p=0.33); LOSO 예측 R² −0.12, 연구 내 −0.02. $\hat\kappa$의 귀무 하한을 보이는 대조로 사용. 건강 성인 대표본(cMD3 건강 연구 재수집)에서 연구 내 중심화 BMI로 다시 검정하되, 결과와 무관하게 헤드라인 아님.
- **추정량**: 연구 고정효과 + 연령·성별 공변량 OLS로 edge 질량을 BMI에 회귀 → $\hat\beta_e$ (BMI 1 kg/m² 당 clade 질량 변화), 수송 속도 $\hat\kappa=\sum_e b_e\lvert\hat\beta_e\rvert$ (BMI 1단위당 $W_1$). 정리 E-2에 의해 보존·분해가 정확하다.
- **표본**: 질병 없는 성인(질병 효과와 BMI 혼동 방지) 주분석, 전체 표본 민감도 분석.
- **추가 산출**: 연구별 $\hat\beta_e^{(k)}$ 메타분석($\tau^2$, $I^2$), E-5 응집/교체 지수(예: *Prevotella copri* 하위 clade 간 교체가 있는지).
- **기준점**: *Christensenellaceae* 음의 연관(Goodrich 2014) 재현 여부.

#### U-04 배변 굳기 (P1)
- Bristol 1–7을 (a) 연속, (b) 순서형(1–2 / 3–5 / 6–7 구간; 구간은 사전 고정, 사용자 결정 가능)으로 분석. POYET(정밀 metadata, 소표본)와 HMC(대표본 16S, 거친 범주) 사이 방향 일치가 주 결과.
- 해석 한계: Bristol 점수는 대장 통과시간(colonic transit)의 대리지표이며 장 신경계 기능을 직접 측정하지 않는다.

#### U-05 대사체 (P1)
- 대사체 $c$의 로그 농도(데이터셋 고유 정규화 유지, 연구 내 표준화)를 표현형으로 E-2 적용 → "해당 대사체와 함께 움직이는 계통 질량". 화합물 군: SCFA(아세트산·프로피온산·부티르산), 2차 담즙산(deoxycholate, lithocholate), 트립토판 대사(indole, indole-3-propionate 등) — 이름은 각 데이터셋 `mtb.map.tsv`의 HMDB/KEGG ID로 통일.
- 장 호르몬과의 연결은 "문헌상 경로"(SCFA→FFAR2/3, 2차 담즙산→TGR5 → L세포 GLP-1/PYY)로만 서술하고 데이터로 주장하지 않는다(협의회 B 역할이 문헌 확인).

#### U-08 W1 dysbiosis 점수 (P1)
- 표본 $i$의 점수 $\mathrm{DS}_i=\mathrm{median}_{j\in\mathcal R,\ \mathrm{subj}(j)\neq\mathrm{subj}(i)} W_1^T(p_i,p_j)$, $\mathcal R$=건강 참조 표본.
- 검증: HMP2 공식 dysbiosis 점수와 Spearman 상관, 활동성 지표(calprotectin, 로컬 Franzosa/iHMP metadata) 예측력 비교, GMWI2와 비교.
- 주의: $W_1$ 중앙(Fréchet median)을 "edge별 중앙값"으로 대신하면 부모 질량 = 자식 질량 합 조건이 깨질 수 있어 유효한 조성이 아니다. 그래서 바리센터(barycenter)가 아니라 참조 **표본 집합까지의 중앙 거리**로 정의한다.

### 5.4 공개 데이터로 할 수 **없는** 것 (정직한 한계)
| 사용자 아이디어 | 판정 | 이유 / 대안 |
|---|---|---|
| 장 신경계(ENS) 건강 예측 | 불가 | 공개 microbiome 데이터에 ENS 기능의 정답 라벨이 없음. 대안: Bristol·배변빈도(U-04), IBS 하위형, 기능 프로파일 기반 장-뇌 모듈(gut-brain modules; Valles-Colomer 2019) 탐색(P2, 가설 생성) |
| 장 호르몬(GLP-1, PYY, serotonin) 예측 | 대체로 불가 | 혈장 호르몬 + 대변 metagenome 공개 쌍 자료가 드묾. cMD 초기판 metadata 필드 목록에 `glp-1 (pmol/L)`이 있음 → 어느 연구인지, 현재 cMD에 남아 있는지 확인 `[NEEDS CHECK]`. 대안: 대사체 대리지표(U-05) |
| 대변으로 용종 예측 | 부분 가능 | 선종 표본은 수백 단위로 공개됨(U-01). 예측 성능은 낮을 수 있어 "초기 이동 계통의 재현"을 주 결과로 |
| 데이터 주인의 BMI 예측 | 가능하나 정확도 낮을 가능성 | 예측보다 E-2 수송 회귀(연관 구조)를 주 결과로, 예측은 보정된 구간(CQR)과 함께 |

---

## 6. 기둥 2 — Input

### 6.1 `microflow_data/raw/` 폴더 목록과 판정
| raw 폴더 | 정체·출처 | 내용·형식 `[MEASURED]` | 크기 | v2 필요성 | 조치 |
|---|---|---|---|---|---|
| `16s/gmrepo/` | GMrepo v3 일괄 다운로드 (https://gmrepo.humangut.info) | `abundance/species_abundance.txt(.gz)`: long, 열 `loaded_uid, ncbi_taxon_id, taxon_rank_level(genus/species 혼재), relative_abundance(%), accession_id(run)`; `metadata/sample_to_run_info.txt`: `project_id, run_id, sample_id, experiment_type(AMPLICON/METAGENOMIC), disease(MeSH), phenotype, country, sex, host_age, BMI, ...`; `gmrepo_microflow_ibd_control_mapping.*`(v1 파생); `markers/`(GMrepo 사전계산 marker); `api_cache/` 비어 있음. 폴더 이름은 16s지만 shotgun도 포함 | 430 MB | **유지(부분)**: METAGENOMIC + `project_id` 층화, BMI/연령 metadata. AMPLICON NCBI-taxid 프로파일은 GG2에 정확히 배치할 수 없어 tree 분석에서 제외 | R-3 변환기, AMPLICON 경로 폐기(deprecate) |
| `cmd/` | curatedMetagenomicData(cMD, Bioconductor) IBD pull (`scripts/cmd_pull_ibd.R`) | `cmd_ibd_counts_species.tsv`: wide, 행 `species:<name>`, 값 = cMD 추정 count(상대풍부도×reads 계열) `[NEEDS CHECK 정의]`; metadata 530 표본(NielsenHB_2014 318, HMP_2019_ibdmdb 130, IjazUZ_2017 50, HallAB_2017 32) | 1.2 MB | **재수집** | R-1: 전체 metadata, MetaPhlAn 원 tree(rowTree) 함께 내보내기 |
| `cmd_crc/` | cMD CRC pull (`scripts/cmd_pull_crc.R`) | 7 studies 1,146 표본, CRC 572 / 대조 568 / NA 6; 선종 제외; metadata 45열(BMI, age, ajcc, tnm, fobt 등) | 2.9 MB | **재수집** | 선종·병기 포함 재수집 (U-01) |
| `fairness/awigen2/` | AWI-Gen 2 아프리카 WGS (v1 공정성 계획) | 비어 있음 | 0 | 폐기 후보 | 공개 접근 여부 확인 `[NEEDS CHECK]`; 통제접근이면 제외 |
| `fairness/korean_ibd/` | SRA PRJNA978516 (경희대 의대, 16S amplicon, MiSeq paired, 평균 602 bp, 640 runs) | `metadata/SraRunInfo.csv`, `SraAccList.csv`만 있음; `fastq/`, `sra/` 비어 있음; RunInfo의 Disease 열 비어 있음 | 0.3 MB | 선택(P2) | FASTQ→DADA2→GG2 처리가 필요해 무거움. 표현형은 BioSample 속성에서 확인 `[NEEDS CHECK]` |
| `greengenes2/2024.09/` | Greengenes2 (McDonald 2023) | phylogeny nwk(427 MB), taxonomy, qza | 772 MB | **유지** (16S 경로) | HMC(2022.10)와 ID 호환성 점검 (A-17) |
| `gtdb/latest/` | GTDB r232 (https://gtdb.ecogenomic.org) | `bac120_r232.tree`, `bac120_r232.sp_labels.tree`, `bac120_taxonomy_r232.tsv`, `sp_clusters_r232.tsv`(199,923 종 cluster) | 248 MB | **유지(민감도용)** | 주 release는 r220으로 변경(D-02). r232는 이름 변화 민감도 분석에만 사용 |
| `gtdb/release220/` (신규, 사용자 수동 다운로드) | GTDB r220 (https://data.gtdb.ecogenomic.org/releases/release220/220.0/) | 루트: `bac120_r220.tree`, `bac120_taxonomy_r220.tsv.gz`, `bac120_metadata_r220.tsv.gz`, `ar53_r220.tree`, `ar53_taxonomy_r220.tsv.gz`, `ar53_metadata_r220.tsv.gz`, `VERSION.txt`, `RELEASE_NOTES.txt`, `METHODS.txt`, `FILE_DESCRIPTIONS.txt`, `MD5SUM.txt`; `auxillary_files/`: `*.sp_labels.tree`, `sp_clusters_r220.tsv`, `metadata_field_desc.tsv`, `synonyms.*_r220.tsv`, `ncbi_vs_gtdb_*`/`gtdb_vs_ncbi_*` 표, `ncbi_taxdump_20230912.tar.gz` | 약 0.5 GB `[NEEDS CHECK]` | **필수(주 tree)** | MetaPhlAn 4.2+ SGB→GTDB 대응(r220)과 직접 호환. `scripts/prepare_gtdb_tree.py`는 접미사 없는 이름(`bac120.tree`, `sp_clusters.tsv`)을 가정하므로 `--release r220` 인자로 파일명을 받도록 수정(T1.x). bac120과 ar53는 별도 tree라 가지 길이를 직접 비교할 수 없음 → 고세균은 별도 분석 또는 합치지 않음 |
| `hlrmdb/` | HLRMDB (NAR 2026; long-read/hybrid 인간 microbiome DB) | 비어 있음 | 0 | 폐기 | v6에서 이미 제외(표본 비중 작음). long-read는 v2 범위 밖 |
| `hmc/zenodo_v1.1.1/` | Human Microbiome Compendium (Abdill et al.; 16S, SRA 일괄 처리) | `metadata/sample_metadata.tsv` 168,464 표본(`srs, project, srr, library_strategy, geo_loc_name, iso, region`); `metadata/tags.tsv.gz`: BioSample key-value 속성, 서로 다른 tag 2,546종; `taxonomy/taxonomic_table.csv.gz`: **속 수준 read count**; `qza/gg2-2022.10-cref99.biom.qza`; `projects.csv`(증폭 영역, kit, 조건) | 433 MB | **유지(핵심)** | R-4: tags → 표준 표현형(BMI, 연령, 성별, 배변 굳기, 용종 이력) |
| `microbiome-metabolome-curated-data-main/` | Borenstein lab 장 microbiome–대사체 큐레이션 자원(Muller 2022; GitHub borenstein-lab) | 14 데이터셋 폴더: `metadata.tsv`, `genera(.counts).tsv`, (일부) `species(.counts).tsv`, `mtb.tsv`, `mtb.map.tsv`. 종 수준 보유: ERAWIJANTARI, FRANZOSA, MARS, WANG, YACHIDA, iHMP | 1.1 GB | **유지(핵심)** | R-2 변환기 (U-01, U-04, U-05) |
| `QinJ_2010/` | GigaDB 100064 IGC 유전자 카탈로그(1,267 표본) + Qin 2010 보충 PDF | `IGC.genus.normalization.ProfileTable.gz`(속 수준), `IGC.annotation_OF.summary.gz`(유전자 주석) | 222 MB | 폐기 | 속 수준·유전자 카탈로그 시대 자료; MetaHIT 표본은 cMD에 포함되어 중복 |
| `wgs_profiles/cmd_tsvs/` | 과거 cMD 연구별 내보내기 | HMP_2019_ibdmdb, KosticAD_2015(영아 T1D), NielsenHB_2014, SchirmerM_2016(네덜란드 건강 성인; BMI 포함) | 5 MB | 유지(레거시) | R-1 통합 재수집으로 대체(cMD 버전 혼재 방지) |
| `wgs_profiles/hmp2_ibdmdb/` | IBDMDB (https://ibdmdb.org) 2018-08-20 산출물 | `mgx/merged_taxonomy/taxonomic_profiles*.tsv.gz`(MetaPhlAn 누적 계급 행), `optional_function/{ecs_3,pathabundances_3}.tsv.gz`(HUMAnN), `metadata/hmp2_metadata_2018-08-20.csv`, `dysbiosis_scores.tsv` | 148 MB | **유지** | R-5 변환기, U-08 검증 기준 |

**새로 받아야 할 공개 자료 (무료)**: GTDB genome metadata, cMD 재수집(선종·병기·전 metadata·rowTree), (MetaPhlAn 4 자료를 쓸 경우) MetaPhlAn 4.3(2026-11-26, DB `mpa_vJan26_CHOCOPhlAnSGB_202611`; 세균·고세균 marker는 vJan26와 같음, 진핵생물은 `t__EGB` 행) 및 SGB→GTDB 대응 파일(4.2부터 r220), (필요 시) GG2 2022.10 tree, 커피 연구 Zenodo 자료(P2), GMWI2 도구(U-08 비교).

### 6.2 `processed/` 현황과 v2 처리
| processed | 형식 문제 | v2 처리 |
|---|---|---|
| `cmd_crc_v1`, `cmd_ibd_v1`, `franzosa_ibd_v1`, `gmrepo_gtdb_species_v1` | long TSV, `manifest.json`, metadata가 5열로 축소 | raw에서 재생성 |
| `crc_/ibd_shotgun_multistudy_v1`, `ibd_gtdb_country_loco_v1*` | wide parquet/TSV, prevalence 필터·tree 필터가 이미 적용됨(분석 단계 처리를 변환 단계에 섞음) | 분석 설정으로 이동, 번들은 필터 없는 원 자료 |
| `hmp2_v1`, `gmrepo_v1` | 가짜 정수 count(scale 1e3/1e5), genus 말단, `Country`에 site 이름 | 폐기 후 재생성 |
| `gtdb_tree` | 종 라벨 tree + `species_to_leaf.parquet` | `trees/` 하위로 이동, crosswalk 산출물 추가 |

기존 v1 번들은 삭제하지 않고 `DEPRECATED.md` stub를 넣어 무력화한다(v1 관행 계승).

### 6.3 v2 표준 입력 계약 요약 (전문은 `INPUT_SPEC_v2.md`)
1. 번들 = 6개 파일 + 검증기 산출 `qc_report.json`.
2. `abundance.parquet`는 long 형식(`sample_id, feature_id, value`), 0은 저장하지 않음, `value_type` ∈ {`relative_abundance`(비율 0–1), `read_count`, `estimated_count`}.
3. 변환 단계 금지: 반올림·가짜 count·pseudocount·rarefaction·재정규화·필터링·계급 혼합·ID 변경·표현형 추론.
4. 미분류(unclassified) 질량은 `__UNCLASSIFIED__` feature로 보존(배치율 계산에 필요).
5. 표현형은 표준 열 이름·단위·어휘를 따르고, 원 열은 `extra__<원래이름>`으로 모두 보존.
6. GTDB 대응(mapping)은 LLM이 하지 않는다. LLM은 원 ID·원 계통 문자열·NCBI taxid만 채우고, `microflow map-taxonomy`가 결정론적으로 채운다.

### 6.4 LLM 변환 워크플로
| 단계 | 담당 | 내용 | 산출 |
|---|---|---|---|
| 1 | 사람 | raw 폴더·원천 URL·논문 DOI를 지정 | 작업 지시 |
| 2 | LLM | raw 파일 구조 조사(열 이름, 행 수, 값 범위, 계급, 단위) → `CONVERSION_NOTES.md` 초안 | 조사 노트 |
| 3 | LLM | INPUT_SPEC §8의 원천별 레시피에 따라 변환 스크립트 `scripts/converters/<source>_v2.py` 작성(Context7로 pandas/pyarrow API 확인) | 스크립트 |
| 4 | 도구 | `microflow validate-input processed/<id>` | `qc_report.json` |
| 5 | LLM | 오류(Error) 0이 될 때까지 수정, 경고(Warning)는 노트에 사유 기록 | 수정본 |
| 6 | 사람 | 노트·경고 검토, 표현형 매핑 승인 | 승인 |
| 7 | 도구 | `microflow map-taxonomy` → `features.tsv` GTDB 열 + 모호성 보고 | 최종 번들 |

### 6.5 원천별 변환 작업
| 레시피 | 원천 | 핵심 주의점 |
|---|---|---|
| R-1 | cMD (R `curatedMetagenomicData`) | `counts=TRUE`의 의미 확인 `[NEEDS CHECK]`; 상대풍부도 단위(%)→비율; rowTree 내보내기; `study_name`→`study_id`; `NCBI_accession`에서 project 도출 |
| R-2 | Borenstein 자원 | 종 파일이 있는 데이터셋은 종, 없으면 속(별도 번들); `Study.Group`→표준 표현형; `mtb.tsv`는 별도 `metabolites.parquet`(선택 파일) |
| R-3 | GMrepo | METAGENOMIC만; species 행만(genus 행 제거); % → 비율; `project_id` 필수; run→sample 다중 run 합치기 규칙 |
| R-4 | HMC | GG2 cref99 biom(feature 수준 count) 사용; tags 정규화 사전(INPUT_SPEC 부록 A) 적용 |
| R-5 | HMP2/IBDMDB | MetaPhlAn 누적 계급 표에서 `s__` 말단 행만; 반복측정 전부 유지(기저 선택은 분석 설정) |

---

## 7. 기둥 3 — Tool: 수학·통계 v2 설계

### 7.1 표기와 기본 항등식
뿌리 있는 계통수 $T=(V,E,b)$, 잎(leaf) 집합 크기 $m$, edge $e$는 자식 노드로 식별, $\Gamma(e)$는 $e$ 아래 잎 집합, 가지 길이 $b_e\ge 0$. 사건행렬(incidence matrix) $A\in\{0,1\}^{\lvert E\rvert\times m}$, $A_{ej}=\mathbb 1[j\in\Gamma(e)]$. 조성 $p\in\Delta^{m-1}$의 edge 질량 $\pi(p)=Ap$.

$$W_1^T(p,q)=\sum_{e\in E} b_e\,\big\lvert (A(p-q))_e\big\rvert=\big\lVert \mathrm{diag}(b)\,A\,(p-q)\big\rVert_1$$

총질량 0인 부호측도(signed measure) $\mu$의 KR 노름 $\lVert\mu\rVert_{\mathrm{KR}}=\sum_e b_e\lvert(A\mu)_e\rvert$. 따라서 $W_1^T(p,q)=\lVert p-q\rVert_{\mathrm{KR}}$.

**성질 (v2 설계의 근거)**
- (P1) 선형성: $\pi$는 $p$에 대해 선형 → edge 질량의 선형 추정량은 잎 수준 추정량에 $A$를 곱한 것과 같다.
- (P2) 보존: 뿌리 자식 edge 집합 $R$은 잎을 분할하므로 $\sum_{e\in R}(A\mu)_e=\mathbf 1^\top\mu$. 총질량 0인 $\mu$에서 0.
- (P3) 부모=자식 합: 내부 노드 $v$의 부모 edge $e(v)$와 자식 edge 집합 $C(v)$에 대해 $(A\mu)_{e(v)}=\sum_{c\in C(v)}(A\mu)_c$ (질량은 잎에만 있음).
- (P4) $W_1^T$는 $L_1$ 임베딩 거리 → 음의 형(negative type) 거리. 따라서 모든 $t>0$에서 $\exp(-tW_1^T)$는 양정치(positive definite) 커널(Schoenberg). 반면 $W_1^T$ 자체는 일반적으로 유클리드 임베딩이 불가하여 PCoA에서 음의 고유값이 생길 수 있다($\sqrt{W_1^T}$는 유클리드 임베딩 가능).

**수치 검증 `[MEASURED]`** (`docs/v2/verify_v2_identities.py`, 무작위 tree $m=40$, seed 20261129):
| 항등식 | 최대 오차 |
|---|---|
| 닫힌형식 $W_1$ = LP 최적수송(POT `ot.emd2`, tree 경로거리 비용), 50쌍 | $1.1\times10^{-15}$ |
| 이분 $y$ + 연구 고정효과 OLS 기울기 = CMH 가중 층화 흐름 $A(P^*-Q^*)$ | $4.3\times10^{-16}$ |
| edge OLS 기울기 = $A\times$(잎 OLS 기울기) | $4.2\times10^{-16}$ |
| 보존 $\lvert\sum_{e\in R}\hat\beta_e\rvert$ (이분 / 연속+공변량) | $2.8\times10^{-16}$ / $9.5\times10^{-18}$ |
| 분해 $\sum_e b_e\lvert\hat\beta_e\rvert = W_1^{\mathrm{LP}}(P^*,Q^*)$ | $7.8\times10^{-16}$ |
| 층 내 순열 분산 해석식 / Monte Carlo(4,000회) 비율 (이분, 연속) | 중앙값 1.004 / 0.992 (범위 0.94–1.06) |
| 경로 차이 $L-D$ = 부호 불일치 edge로부터 예측한 값; 단조 경로에서 $L-D$ | 일치(0.542052); $0$ |
| 부모 흐름 = 자식 흐름 합 | $2.8\times10^{-17}$ |

### 7.2 추정량 계열 (Estimator family)
모든 추정량은 표본별 edge 질량 행렬 $\Pi=PA^\top\in[0,1]^{n\times\lvert E\rvert}$ 위의 선형 연산이다(엔진 핵심 원칙: "한 번 계산, 이후 행렬 연산만").

**E-1 층화 이분 흐름 (stratified two-group flow)** — v1 풀링 평균 대체
층 $k$의 사례 평균 $\bar P_k$, 대조 평균 $\bar Q_k$, 가중치 $\omega_k\propto n_{1k}n_{0k}/n_k$ (합 1).
$$P^*=\sum_k\omega_k\bar P_k,\quad Q^*=\sum_k\omega_k\bar Q_k,\quad \hat f=A(P^*-Q^*),\quad W_1^T(P^*,Q^*)=\sum_e b_e\lvert\hat f_e\rvert$$
- $P^*,Q^*$는 조성의 볼록결합이므로 유효한 조성 → 분해·보존이 정확.
- 사례 또는 대조가 없는 층은 $\omega_k=0$ (GMrepo 단일 라벨 프로젝트는 자동으로 추론에서 빠짐; 빠진 표본 수를 보고).
- 이 가중치는 연구 고정효과 OLS의 이분 기울기와 같다(§7.1 수치 검증). 즉 E-1은 E-2의 특수경우.

**E-2 수송 회귀 (transport regression)** — v2 핵심
$$\pi_e(p_i)=\alpha_{e,k(i)}+\beta_e\,y_i+\gamma_e^\top z_i+\varepsilon_{ie}$$
모든 edge에 같은 설계행렬(연구 고정효과 $\alpha$, 관심 표현형 $y$, 공변량 $z$)로 OLS를 적합한다.
- **정리 E-2** (선형성·보존·분해): (i) $\hat\beta_e=\sum_j A_{ej}\hat\beta^{\text{leaf}}_j$; (ii) 절편 또는 고정효과가 있으면 $\sum_{e\in R}\hat\beta_e=0$; (iii) 다른 변수를 고정하고 $y$를 $\Delta$만큼 바꿀 때 적합 평균 조성 간 $W_1^T=\lvert\Delta\rvert\,\hat\kappa$, 여기서
$$\hat\kappa=\sum_e b_e\lvert\hat\beta_e\rvert=\lVert\hat\beta^{\text{leaf}}\rVert_{\mathrm{KR}}$$
를 **수송 속도(transport speed)** 라 부른다. 증명: (i) OLS 계수는 반응변수에 선형이고 $\pi_e=A_{e\cdot}p$; (ii) $\sum_{e\in R}\pi_e=1$이므로 상수 반응의 기울기 = 0; (iii) KR 노름 정의.
- 주의: 외삽(extrapolation)에서 적합 평균이 단체(simplex) 밖으로 나갈 수 있으므로 $\hat\kappa$는 "부호측도의 KR 노름"으로 해석한다.
- 주의: edge별 GLS/혼합모형(LMM)이나 beta 회귀는 edge마다 가중이 달라 (i)–(iii)이 깨진다. 이들은 선택된 edge의 민감도 분석에만 쓴다. 반복측정은 OLS 점추정 + 피험자 군집 bootstrap/순열로 처리한다.
- 비선형: $y$를 스플라인 기저(spline basis)로 확장하면 국소 속도 $\kappa(y)=\sum_e b_e\lvert\partial_y\hat m_e(y)\rvert$.
- 편향: $\mathbb E\lvert\hat\beta_e\rvert\ge\lvert\beta_e\rvert$ → 귀무에서도 $\hat\kappa>0$. 순열 귀무분포 평균을 함께 보고하고 초과량 $\hat\kappa-\mathbb E_0[\hat\kappa]$를 요약치로 쓴다.

**E-3 순서형 수송 경로 (ordinal transport path)**
단계 $s=0,\dots,S$의 층화 평균(단계 더미의 고정효과 회귀) $\hat P_s$, 단계 간 흐름 $f^{(s)}=A(\hat P_s-\hat P_{s-1})$.
$$L=\sum_{s=1}^S\sum_e b_e\lvert f^{(s)}_e\rvert,\qquad D=\sum_e b_e\Big\lvert\sum_{s}f^{(s)}_e\Big\rvert=W_1^T(\hat P_0,\hat P_S),\qquad M=D/L\in[0,1]$$
- **정리 E-3** (단조성): $D\le L$이며, 등호는 $b_e>0$인 모든 edge에서 0이 아닌 $f^{(s)}_e$들의 부호가 같을 때 그리고 그때만 성립(실수 절대값 삼각부등식의 등호 조건). edge별 $M_e=\lvert\sum_s f^{(s)}_e\rvert/\sum_s\lvert f^{(s)}_e\rvert$.
- 해석: $M_e\approx1$ 진행형(progressive) 계통, $M_e\approx0$ 일시형(transient) 계통. 첫 유의 단계(first significant stage)로 초기/후기 구분.
- 편향: 잡음은 $L$을 키워 $M$을 낮춘다. 단계 라벨 층 내 순열 귀무분포와 bootstrap CI를 함께 보고하고, 끝점 또는 단계 흐름이 유의한 edge에서만 $M_e$를 해석한다.

**E-4 쌍대·종단 흐름 (paired / longitudinal)**
피험자 내 차이 $d_i=p_i^{\text{post}}-p_i^{\text{pre}}$, $\hat f=A\bar d$ (두 평균 조성 간 흐름이므로 분해 정확). 검정: 부호 뒤집기(sign-flip) 순열(대칭 귀무에서 정확). 군 간 차이(카페인 vs 디카페인 재도입)는 이중차분(DiD) $A(\bar d_{\text{caf}}-\bar d_{\text{decaf}})$.

**E-5 응집·교체 지수 (coherence / turnover)**
내부 노드 $v$에서 (P3)에 의해 $\hat f_{e(v)}=\sum_{c\in C(v)}\hat f_c$.
$$C_v=\frac{\lvert\hat f_{e(v)}\rvert}{\sum_{c\in C(v)}\lvert\hat f_c\rvert}\in[0,1],\qquad \mathcal T_v=\sum_{c\in C(v)}\lvert\hat f_c\rvert-\lvert\hat f_{e(v)}\rvert\ge0$$
- $C_v\approx1$: clade 전체가 한 방향으로 이동(응집적 이동). $C_v\approx0$: 자매 하위 clade가 반대로 이동(clade 내 교체; 예: GTDB에서 여러 종으로 나뉜 *Prevotella copri* 계열).
- 상위 계급으로 합산하면 상쇄되는 신호의 양을 정량화 → "어떤 해상도에서 보고해야 하는가"의 근거.

**E-6 깊이(계급) 프로파일 (depth profile)**
edge $e$의 계급 구간 $r(e)$ = $\Gamma(e)$ 잎들의 GTDB 분류 LCA 계급("속 내부", "과 내부" …).
$$W_1^T=\sum_r W_{1,r},\qquad W_{1,r}=\sum_{e:\,r(e)=r}b_e\lvert\hat f_e\rvert$$
결과: 이동이 문(phylum) 수준의 깊은 재편인지, 종 수준의 얕은 교체인지에 대한 비율.

**E-7 공변량 보정 이분 흐름**: E-2에서 $y$=이분 라벨, $z$=연령·성별·BMI·항생제 등. v1 질병 재분석(U-07)의 기본값.

**E-8 $W_1$ dysbiosis 점수**: §5.3 U-08 정의.

### 7.3 추론 (Inference)
| 구성 | 방법 | 비고 |
|---|---|---|
| 귀무가설 | edge별 $H_e:\beta_e=0$, 층 내 교환가능성(exchangeability) | 층 = `project_id` 우선, 없으면 `study_id` |
| 해석적 순열 모멘트 | 이분: $\mathrm{Var}_0(\hat f_e)=\sum_k\omega_k^2 S^2_{ek}(1/n_{1k}+1/n_{0k})$, $S^2_{ek}$=층 $k$의 $\pi_e$ 표본분산(분모 $n_k-1$). 연속(공변량 없음): $\mathrm{Var}_0(\hat\beta_e)=\dfrac{\sum_k SS_{y,k}\,SS_{\pi_e,k}/(n_k-1)}{(\sum_k SS_{y,k})^2}$ | 유한모집단 무작위배정 분산과 선형 순열통계량 분산(Hoeffding)의 직접 귀결. Monte Carlo와 일치 확인(§7.1) |
| 정규 근사 | $z_e=\hat\beta_e/\sqrt{\mathrm{Var}_0}$, 조합 중심극한정리(combinatorial CLT) | 층별 비영(nonzero) 비율이 낮은 edge(규칙: 비영 비율 < 10% 또는 비영 표본 < 20)는 근사 사용 금지 → Monte Carlo |
| Monte Carlo 순열 | 순차 Monte Carlo(Besag & Clifford 1991)로 명백한 귀무 edge는 조기 종료, 상위 edge는 $B\ge m/q$ 확보; $p=(1+\#)/(B+1)$ (Phipson & Smyth 2010) | 극단 꼬리는 일반화 Pareto 근사(GPD; Knijnenburg 2009) |
| 공변량 있을 때 | Freedman–Lane 잔차 순열(Freedman & Lane 1983; Winkler 2014) | 층 내에서만 순열 |
| 반복측정 | 피험자 단위 순열/부호뒤집기, 피험자 군집 bootstrap | 표본 단위 순열 금지 |
| 신뢰구간 | 층화(필요시 피험자 군집) bootstrap, 2,000회, percentile 또는 BCa | $\hat\kappa$, $M$, $C_v$에도 적용 |

### 7.4 다중성(multiplicity)과 보고 단위
1. **주 분석**: 모든 edge에 BH ($q=0.05$). 해석 단위 = edge 수준 FDR.
2. **민감도**: BY(Benjamini–Yekutieli 2001, 임의 의존 하 타당) 결과 병기.
3. **해상도 선택 대안**: treeclimbR(Huang 2021) 또는 계층 FDR(Yekutieli 2008) 비교 실행(정확한 상한 상수는 원문 확인 `[NEEDS CHECK]`).
4. **요약 단위 MCSC (maximal coherent significant clade)**: 유의 edge $e$ 중 $e$의 자식 노드 $v(e)$에서 $C_{v(e)}\ge0.9$이고(말단 edge는 자식이 없으므로 관례상 $C=1$), 부모 edge가 유의하지 않거나 부모 노드의 $C$가 0.9 미만인 것. 임계값 0.9는 작성자 선택(my pick)이며 협의회에서 확정. MCSC는 **서술적 요약**이며 FDR 주장은 edge 수준에서만 한다(선택 후 추론 오류 방지).
5. 순위: $w_e$(거리 기여)와 $\lvert z_e\rvert$(증거) 두 순위를 모두 보고, Kneedle 절단점은 서술적 도구로만.

### 7.5 연구 간 메타분석
- 연구별 E-2 적합 → $\hat\beta_e^{(k)}$, SE.
- edge별 무작위효과(random-effects): REML 또는 Paule–Mandel + HKSJ 보정(연구 수 적을 때) → $\hat\tau^2_e$, $I^2_e$, 예측구간, 부호 일치 비율, leave-one-study-out 영향.
- **주의(중요)**: edge마다 다른 RE 가중치로 합친 벡터는 보존·분해를 만족하지 않는다. 따라서 "분해 가능한 대표 추정치"는 공통 가중치의 E-2(고정효과)이고, RE는 이질성·추론 보조로만 쓴다.

### 7.6 Taxonomy crosswalk와 계통 배치
1. **tree 정책 (D-03)**: (a) 단일 원천 분석 → 원천 고유 tree(예: cMD MetaPhlAn 3 rowTree `[NEEDS CHECK 내용]`, MetaPhlAn 4 SGB tree) 사용 시 배치율 1.0; (b) 원천 혼합 분석 → GTDB 공통 tree + crosswalk.
2. **genome 기반 crosswalk**: GTDB genome metadata로 NCBI 종 taxid × GTDB 종의 genome 수 행렬 $N$. NCBI 종 $s$에 대해 최다 GTDB 종 비율 $\ge\theta$(기본 0.9)이면 그 종에 대응, 아니면 누적 비율 $\ge\theta$를 덮는 GTDB 종들의 LCA 노드에 대응. MetaPhlAn 4 SGB는 공식 SGB→GTDB 파일 사용. $\theta\in\{0.8,0.9,0.95\}$ 민감도.
3. **LCA 배치 (pendant leaf)**: 모호한 질량은 LCA 노드에 길이 0의 가상 잎(pendant leaf)을 붙여 배치한다. 길이 0이므로 기존 모든 쌍의 tree 거리 불변, 가상 잎은 LCA 위 edge들의 질량에만 기여하고 아래 edge에는 기여하지 않는다. (P3)도 유지된다(가상 잎 edge가 $C(v)$의 원소, $b=0$).
4. **QC**: 표본별 질량 기준 배치율 $\rho_i=\sum_{j\ \text{placed}}p_{ij}$ (`__UNCLASSIFIED__` 제외 분모와 포함 분모 둘 다). $\rho_i<0.8$ 표본은 기본 제외(임계값은 설정 가능, 제외 수 보고). v1의 feature 개수 기준 실패율은 폐기.
5. GTDB 내부 노드 라벨 `"<support>:<taxon>"` 파싱 → support를 edge 신뢰도 열로 보고.
6. tree 민감도: GTDB vs 원천 고유 tree vs 분류 tree(가지 길이 1)에서 상위 결과의 순위 상관.

### 7.7 배치효과(batch effect) 정책
| 목적 | 정책 |
|---|---|
| 추론(E-1~E-8) | **보정하지 않고 층화**: 연구/프로젝트 고정효과와 층 내 순열. 표현형을 사용하는 보정 후 같은 표현형을 검정하는 이중 사용(double dipping) 금지 |
| 예측(§7.8) | 실제 DEBIAS-M(`debiasm` 패키지: 분류·회귀·다중과제·온라인 클래스 제공)을 LOSO fold 내부에서만, held-out 라벨 없이 사용 |
| 레거시 | `closed_form_log_center`는 이름을 `cohort_log_center`로 바꾸고 "DEBIAS-M"이라는 표기를 모든 문서에서 제거, ablation으로만 유지 |

### 7.8 예측과 보정(conformal)
- 과제: 이분(선종 vs 대조), 순서형(CRC 연속체), 연속(BMI, 연령, Bristol, 대사체).
- 특징(feature) 후보 ablation: PhILR(v1) / edge 임베딩 $\mathrm{diag}(\sqrt{b})\,\pi(p)$ 등 0에 강건한 edge 질량 특징 `[협의회 결정]` / CLR. 모형: RandomForest, elastic net(단순 기준선), AutoGluon.
- 평가 추정량: LOSO(leave-one-study-out) 평균; 회귀는 MAE, Spearman, $R^2$과 "훈련 평균 예측" 기준선.
- 불확실성: 회귀는 CQR(conformalized quantile regression; Romano 2019) + 연구별 Mondrian, 공변량 이동은 가중 conformal(Tibshirani 2019, $n_{\text{eff}}$ 보고); 순서형은 APS 계열.

### 7.9 계산 공학
| 연산 | v1 | v2 | 복잡도 |
|---|---|---|---|
| edge 질량 | 노드별 Python 루프 | `scipy.sparse` CSR $A$, $\Pi=PA^\top$ (float32 가능) | $O(\mathrm{nnz}(P)\cdot\bar d)$, $\bar d$=평균 깊이 |
| 회귀 | 없음 | 한 번의 QR 분해 후 모든 edge 동시 해: $\hat B=(X^\top X)^{-1}X^\top\Pi$ | $O(np^2+np\lvert E\rvert)$ |
| 순열 | 매 순열 행 평균 | 해석적 모멘트 + 상위 edge만 Monte Carlo (배치 행렬곱) | 선택적 |
| 쌍거리 | 이중 Python 루프 | $\phi=\Pi\,\mathrm{diag}(b)$ 후 chunked cityblock 거리 | $O(n^2\lvert E\rvert)$, $n>5{,}000$이면 층화 부분표본 |
| tree 가지치기 | `shear` | 관측 잎으로 가지치기 + 단항(unary) 노드 병합(가지 길이 합산; $W_1$ 보존) | |

### 7.10 검증·시뮬레이션
| 테스트 | 내용 | 합격 기준 |
|---|---|---|
| 항등식 | `verify_v2_identities.py`를 `tests/v2/test_identities.py`로 이식 | 모든 오차 < $10^{-10}$ |
| 오라클 | scikit-bio `weighted_unifrac(normalized=False)`, POT `emd2` | 상대오차 < $10^{-9}$ |
| 귀무 보정 | 실제 대조 표본에 층 내 가짜 라벨(이분/연속/순서/쌍대) × 층 불균형(사례 비율 0.1–0.9) × 1,000회 | 기각률 ∈ [0.04, 0.06] |
| FDR·검정력 | 반합성(semi-synthetic): 선택 clade에 배수(fold change) 곱한 뒤 재정규화(조성적 spike-in), 반대 방향 자매 clade 시나리오 포함 | FDR ≤ 0.06; 위치 정확도(MCSC vs 심은 clade Jaccard) 보고; 기준선 대비 비교 |
| 기준선 | MaAsLin 3(Nickols 2026), LinDA(Zhou 2022), ANCOM-BC(Lin & Peddada 2020) + tree 집계, treeclimbR, guppy `kr`, edge PCA | 동일 시뮬레이션에서 표로 비교 |
| 회귀(golden) | `estimator="pooled_v1"` 옵션이 v1 `transport_flow.parquet`를 재현 | $\lvert\Delta f_e\rvert<10^{-12}$ |
| 성능 | §4.5 계산 KPI | 10분 이내 |

### 7.11 선행연구 대비 위치 (신규성 표)
| 능력 | 선행연구 | v2의 차이 | 신규성 판정(잠정) |
|---|---|---|---|
| per-edge 질량차 $f_e$, heat tree | Evans & Matsen 2012; guppy `kr_heat`; edge PCA (Matsen & Evans 2013) | 없음 | **신규 아님** (인용) |
| 분류군별 차등풍부(DA) + 공변량 | MaAsLin 3, LinDA, ANCOM-BC | 모든 clade 동시, 정확한 $W_1$ 분해·보존, 선형 척도 | 보완적; 비교 필수 |
| tree 해상도 선택 | treeclimbR, phylofactorization(Washburne 2017) | 수송 일관적 응집/교체 지수 $C_v,\mathcal T_v$, 깊이 프로파일 | 잠정 신규 `[T0.5 검색]` |
| 연속 표현형 × 거리 | Fréchet 회귀(Petersen & Müller 2019), PERMANOVA | 계통 edge로 정확히 분해되는 수송 속도 $\hat\kappa$ | 잠정 신규 `[T0.5 검색]` |
| 질병 연속체 | 병기별 DA(Yachida 2019) | 경로 길이·단조성 분해(정리 E-3) | 잠정 신규 `[T0.5 검색]` |
| 건강 지수 | GMWI2(Chang 2024), HMP2 dysbiosis 점수 | $W_1$ 기반 점수 | 응용 |
| 연구 간 메타분석 | Wirbel 2019, Thomas 2019, cMD3(Manghi 2025) | 계통 수송 메타분석 + 분해 일관성 주의 | 응용 |

---

## 8. 전문가 협의회 (Expert council) 프로토콜

### 8.1 구성
| 역할 | 전문 영역 | 거부권(veto) |
|---|---|---|
| M (수학자) | 최적수송, 측도론, 볼록해석, 조합론 | 수학적 정확성 |
| S (통계학자) | 순열 추론, 다중검정, 메타분석, 교란·설계, conformal | 통계적 타당성 |
| B (미생물·임상 생물학자) | 장 생태, CRC, 대사·비만, 장-뇌 축 | 생물학 해석 오류 |
| BI (생물정보학자) | GTDB/NCBI/MetaPhlAn/GG2, 프로파일러, 재현성, 소프트웨어 | 데이터 처리 오류 |
| Chair (조정자, 투표권 없음) | 안건 준비, 반박 정리, ADR 작성 | 없음 |

### 8.2 소집 조건과 절차 (사용자 확정 규칙, 2026-11-29)
**소집 조건**: 다음 중 하나일 때만 협의회를 연다. (a) 논문의 전체 방향(헤드라인, 주장, 투고처), (b) 분석 방향(주 데이터셋, 주 추정량, 검증 설계), (c) Chair(실행 LLM)가 중대하다고 판단한 사항(되돌리기 어려운 결정, 결과 해석을 바꾸는 결정). 사소한 구현 선택은 협의회 없이 진행하고 ADR에 한 줄로 남긴다.

1. **R0 안건 준비 (Chair)**: 안건을 `P-01…`로 번호화하고, 안건마다 **선택지(rows)** 와 **주요 평가 열(columns)** 을 정의한다. 열은 안건에 맞게 정하되 기본 열은 §8.3. 안건 자료(측정값·문헌)는 모든 위원에게 같은 내용으로 준다.
2. **R1 독립 채점**: 각 위원이 다른 위원의 의견을 보지 않고, **각 선택지 × 각 열마다 별점 1–5(정수, ★)** 를 매기고 근거를 1–2문장 적는다. 산출 `docs/v2/council/<P-id>/R1_<role>.md`.
3. **R2 교차 검토(선택)**: 위원 간 같은 칸의 점수 차가 ≥ 2이거나 거부권이 나오면 R2를 연다. 각 위원이 다른 위원 R1을 읽고 점수를 고칠 수 있다.
4. **결정**: §8.3 규칙. Chair가 `docs/v2/adr/ADR-0xx-<slug>.md`에 점수표 전체, 결정, 반대 의견을 기록하고 사용자 승인으로 확정한다.

### 8.3 기본 평가 열과 결정 규칙
| 열 | 질문 |
|---|---|
| C1 생물학적 의미·새로움 | 선행연구 대비 학계가 새로 배우는 생물학이 있는가 |
| C2 효과 크기·검정력 | 공개 자료로 신호를 검출·재현할 표본과 효과가 있는가 |
| C3 공개 자료 가용성 | 무료·공개 자료로, 감당할 큐레이션 부담 안에서 가능한가 |
| C4 방법 적합성 | 계통수 수송(clade 단위) 관점이 종 목록보다 더 알려 주는가 |
| C5 심사 위험(5=낮음) | 표적 학술지 심사에서 거절될 위험이 낮은가 |
| C6 교차 코호트 재현성 | 독립 연구에서 같은 부호로 재현될 가능성 |

방법론 안건(수식·추론 절차)에서는 열을 Correctness / Necessity / Efficiency / Novelty / Feasibility로 바꾼다.

**집계**: 칸마다 4명 점수의 중앙값(median)을 쓴다. 선택지 점수 = 열 중앙값의 합(최대 30). **결정 규칙**: (i) 해당 분야 위원의 거부권(§8.1)이 있으면 그 선택지는 기각; (ii) 남은 선택지 중 합계 최고를 채택하되, C2 또는 C3 중앙값 ≤ 2인 선택지는 헤드라인이 될 수 없다(공개 자료·검정력 하한); (iii) 1·2위 차이 ≤ 2점이면 두 안을 결합한 안을 Chair가 제시하고 R2에서 재채점한다.

### 8.4 역할별 필수 검토 질문 (R1)
- **M**: 정리 E-2의 (i)–(iii) 증명 완결성; 공변량·스플라인 확장에서 성립 조건; E-3 등호 조건; LCA pendant 배치가 거리를 보존하는지; $\exp(-tW_1)$ 양정치성 주장의 조건; $\hat\kappa$, $M$의 편향 보정 방법.
- **S**: 해석적 순열 분산식과 정규근사 적용 조건; Freedman–Lane 사용 타당성; BH의 PRDS 문제와 BY/treeclimbR 선택; MCSC가 선택 후 추론을 오염시키지 않는지; 층 = 프로젝트 정의의 타당성; RE 메타분석과 분해 일관성; 귀무 시뮬레이션 설계.
- **B**: U-01~U-08 질문의 생물학적 가치와 기준점; 단계 매핑(MP/Stage_0)의 임상 타당성; BMI 주분석에서 "질병 없음" 정의; 대사체–호르몬 연결 서술의 문헌 근거; 상대풍부도 해석 한계.
- **BI**: crosswalk $\theta$ 기준과 LCA 정책; GTDB release 고정(D-02); cMD rowTree 사용(D-03); HMC GG2 버전 문제; INPUT_SPEC의 실행 가능성(LLM이 실수하기 쉬운 지점); 재현성(manifest·해시).

### 8.5 프롬프트 템플릿 (각 역할 공통 골격)
```text
당신은 MicroFlow v2 전문가 협의회의 [역할 이름]입니다. 전문 영역: [영역].
입력: docs/v2/MICROFLOW_V2_PRD.md §[관련 절], docs/v2/INPUT_SPEC_v2.md, 코드 경로 [목록], 측정값 [목록].
과제: 안건 P-01…P-NN 각각에 대해
  1) 각 선택지 × 각 평가 열(§8.3; 안건이 정한 열)마다 별점 1–5와 근거 1–2문장
  2) 오류가 있으면 반례(counterexample) 또는 수식으로 제시
  3) 더 엄밀하거나 효율적인 대안과 그 근거 문헌(DOI 확인된 것만)
  4) 판정 Accept / Modify / Reject와 필요한 수정
규칙: 추측은 [NEEDS CHECK]로 표시. 확인하지 않은 인용 금지. 다른 역할의 의견은 R2 전에는 보지 않음.
출력 형식: 안건별 표 1개 + 자유 서술 300단어 이내.
```

### 8.6 비용 관리 (D-01)
| 방식 | 장점 | 단점 |
|---|---|---|
| (a) 하위 agent 4개 × 2라운드 = 8 세션 | 독립성 높음 | 세션 비용 증가(사용자 지적 사항) |
| (b) 단일 세션 순차 역할 수행 + 역할별 파일 분리 | 비용 낮음 | 독립성 약함 → Chair가 반대 의견을 의무적으로 1개 이상 생성 |
| (c) 혼합: M·S만 하위 agent, B·BI는 단일 세션 | 수학·통계 독립성 확보 | 중간 비용 |
기본값: **(c)**. 이 계획서 작성 과정에서 작성자가 수행한 예비 감사(§3)와 수치 검증(§7.1)은 협의회 R1의 입력 자료이며 협의회 판정을 대신하지 않는다.

---

## 9. 아키텍처와 repo 변경

```mermaid
flowchart LR
  RAW[raw 원천] --> CONV[LLM 변환기 + INPUT_SPEC v2]
  CONV --> VAL[validate-input]
  VAL --> MAP[map-taxonomy: crosswalk + LCA]
  MAP --> TREE[tree 정책: 원천 고유 또는 GTDB]
  TREE --> INC[sparse incidence: edge 질량]
  INC --> EST[E-1..E-8 수송 회귀 계열]
  EST --> INF[추론: 해석적 순열, Monte Carlo, bootstrap]
  INF --> MULT[다중성 + MCSC + 메타분석]
  INC --> PRED[예측 + conformal, fold 내부 DEBIAS-M]
  MULT --> OUT[edge 표, 요약, 그림]
  PRED --> OUT
  OUT --> ANA[LLM Analyst, MCP]
```

| 경로 | 상태 | 내용 |
|---|---|---|
| `docs/v2/` | 신규 | PRD, INPUT_SPEC, ADR, council, prereg(사전등록 분석계획) |
| `src/microflow/io/spec_v2.py`, `io/validate_v2.py` | 신규 | pandera 표 스키마 + pydantic manifest, 검사 V-001… |
| `src/microflow/taxonomy/{crosswalk,lca}.py` | 신규 | NCBI/SGB → GTDB, LCA pendant |
| `src/microflow/engine/incidence.py` | 신규 | sparse $A$, $\Pi$ |
| `src/microflow/engine/{regression,path,paired,coherence,depth,dysbiosis}.py` | 신규 | E-1~E-8 |
| `src/microflow/engine/{inference,multiplicity,meta}.py` | 신규 | §7.3–7.5 |
| `src/microflow/engine/{tree,distance,ingest,biomarkers}.py` | 수정 | 벡터화, 라벨 파서, 질량 QC, `pooled_v1` 호환 |
| `src/microflow/preprocessing/batch.py` | 수정 | `cohort_log_center` 이름 변경, `debiasm` 래퍼 |
| `src/microflow/downstream/{conformal_regression,ordinal}.py` | 신규 | CQR, 순서형 |
| `src/microflow/cli/*` | 수정 | `validate-input`, `map-taxonomy`, `transport fit/infer` |
| `src/microflow/mcp_servers/transport_tools.py` | 수정 | 새 추정량 노출, Pydantic 경계 검증 |
| `src/microflow/analyst/prompts.py` | 수정 | 선행연구 귀속($f_e$), 상대풍부도·비인과 문구 의무화 |
| `scripts/converters/*_v2.(py,R)` | 신규 | R-1~R-5 |
| `tests/v2/*` | 신규 | §7.10 |

---

## 10. 로드맵: 단계·작업·완료 기준·관문

총 예상 기간: 13–17주(1인 연구자 기준, 사용자 검토 시간 제외). 각 Task의 DoD는 "테스트 통과 + 산출 파일 존재 + 사용자 승인"을 포함한다.

### Phase 0 — 분기·기준선 고정 (약 1주)
| Task | 내용 | 산출 | DoD |
|---|---|---|---|
| T0.1 | `git switch -c version2` (main@068c604에서), 태그 `v1.0.0-final` 제안. **현재 `.gitignore` 37행 `docs/`가 `docs/` 전체를 무시**하므로(2026-11-29 `git check-ignore`로 확인) 이 브랜치에서 `docs/` → `docs/*` + `!docs/v2/`로 바꿔야 `docs/v2/`(PRD, INPUT_SPEC, 검증 스크립트)가 git에 포함된다(부모 디렉터리가 제외되면 하위 파일 재포함이 불가하므로 `docs/*` 형태가 필요) | 브랜치, `.gitignore` diff | `git check-ignore docs/v2/INPUT_SPEC_v2.md`가 아무것도 출력하지 않음; 사용자 승인 후 commit·push |
| T0.2 | `docs/v2/adr/ADR-000-template.md`, D-01~D-07 결정 기록 | ADR | 사용자 확인 |
| T0.3 | A-12 문서 오류, A-08 명칭, A-01 신규성 서술 정정(README, v6_03, 원고) | diff | `git diff --stat` 승인 |
| T0.4 | v1 golden 파일 해시 고정(`runs/*_pilot/transport_flow.parquet`, `permanova.json`) | `tests/golden/` | 해시 기록 |
| T0.5 | 선행연구 검색: E-2/E-3/E-5/E-6 신규성(키워드: phylogenetic Kantorovich-Rubinstein regression, tree-Wasserstein regression, edge flow monotone, UniFrac continuous covariate) | `docs/v2/prior_art.md` | DOI 확인된 문헌만 |
| T0.6 | 협의회 R1–R2 (설계) | `docs/v2/council/` | ADR 확정 |

### Phase 1 — 입력 계층 (2–3주)
| Task | 내용 | DoD |
|---|---|---|
| T1.1 | INPUT_SPEC_v2 확정(협의회 BI·S 반영) | spec_version 2.0.0 태그 |
| T1.2 | `validate-input` 구현(pandera `/unionai-oss/pandera`, pydantic) | 규격 예제 통과, 고의 오류 예제 실패 |
| T1.3 | crosswalk 구현 + 단위 테스트: NCBI→GTDB r232 예시 `Blautia wexlerae→Blautia_A wexlerae`, `Agathobacter rectalis→Roseburia rectalis`, `Ruminococcus bromii→Ruminococcoides bromii`, `Ruminococcus gnavus→Mediterraneibacter gnavus`, `Bacteroides vulgatus→Phocaeicola vulgatus`, `Segatella/Prevotella copri→LCA(Prevotella copri_*)` | 테스트 통과, 모호성 보고서 |
| T1.4 | LCA pendant 배치 + 질량 QC (`engine/ingest.py`) | 항등식·거리 보존 테스트 |
| T1.5 | 변환기 R-1~R-5 (LLM 작성, 사람 검토) | 모든 P0 번들 검증 오류 0 |
| T1.6 | v1 processed 번들 무력화(`DEPRECATED.md`), v2 번들 재생성 | 목록표 |
| T1.7 | tree 준비(`scripts/prepare_trees_v2.py`): GTDB 고정 release, cMD rowTree, GG2 호환성 | manifest + 해시 |
| **G0-v2** | 관문: P0 번들 검증 통과, shotgun 배치율 중앙값 ≥ 0.95, crosswalk 테스트 통과 | 미달 시 Phase 2 진입 금지 |

### Phase 2 — 엔진 v2 (3–4주)
| Task | 내용 | DoD |
|---|---|---|
| T2.1 | sparse incidence, 벡터화 edge 질량 | v1과 수치 동일, 속도 벤치마크 |
| T2.2 | E-1/E-2/E-7 (`regression.py`), 불변식 assert | 정리 E-2 테스트 |
| T2.3 | E-3 (`path.py`) | 정리 E-3 테스트 |
| T2.4 | E-4 (`paired.py`) | 부호뒤집기 정확성 테스트 |
| T2.5 | E-5/E-6/E-8 + GTDB 라벨 파서 | 단위 테스트 |
| T2.6 | 추론(`inference.py`): 해석적 모멘트, 순차 MC, GPD, Freedman–Lane, bootstrap | MC 대비 분산 비 0.95–1.05 |
| T2.7 | 다중성(`multiplicity.py`): BH, BY, MCSC, treeclimbR 비교(R) | 시뮬레이션 FDR 표 |
| T2.8 | 메타분석(`meta.py`) | 알려진 예제 재현 |
| T2.9 | 거리 벡터화, 층화 PERMANOVA + PERMDISP | 오라클 일치 |
| T2.10 | 배치 모듈 정리 + `debiasm` 래퍼(fold 내부 전용 API 가드) | 추론 경로 호출 시 예외 |
| T2.11 | 검증·시뮬레이션 스위트 §7.10 | 모든 기준 충족 |
| T2.12 | 협의회 R1–R2 (결과 검토) | ADR |
| **G1-v2** | 관문: 1종 오류·FDR·계산 KPI 충족 | 미달 시 원인 ADR 후 재작업 |

### Phase 3 — 생물학 활용 (3–4주)
| Task | 내용 | DoD |
|---|---|---|
| T3.0 | 사전등록 분석계획 `docs/v2/prereg/ANALYSIS_PLAN_U01.md`, `_U02.md` (결과 보기 전 고정: 표본 정의, 단계 매핑, 공변량, 주 결과, 재현 기준) | 사용자 승인 후 잠금(해시) |
| T3.0 | U-00 질병 간 분해: 질병 집합 사전등록 → 연구 내 $\hat f^{(d)}$ → $g^{\mathrm{LP}}$, $r^{(d)}$ → P01-A1~A8 | 사전등록 문서, 그림·표·재현 보고, 구강 점수 비교표 |
| T3.1 | U-01 CRC 연속체 (2차, 사전등록) | 검증 그림 1개 + 동등성 한계 |
| T3.2 | U-02 BMI (보정·음성 대조) | $\hat\kappa$ 잡음 하한 그림 |
| T3.3 | U-04 배변 굳기 | 〃 |
| T3.4 | U-05 대사체 | 〃 |
| T3.5 | U-08 dysbiosis 점수 검증 | HMP2 점수와 상관 보고 |
| T3.6 | U-07 v1 질병 재분석(IBD: 혼합 프로젝트 한정) | v1 대비 변화표 |
| T3.7 | 협의회 R1–R2 (생물학 해석) | ADR |
| **G2-v2** | 관문: U-00 사전 고정 clade 부호 검정 통과(질병당 연구 ≥ 5개) + P01-A3 증분 가치 판정 + GMrepo/HMP2 외부 재현 보고; U-01·U-02 결과 보고(실패도 보고) | |

### Phase 4 — 예측·보정 (약 2주)
| Task | 내용 | DoD |
|---|---|---|
| T4.1 | LOSO 예측(이분·순서·연속), 특징 ablation | 표 |
| T4.2 | CQR + Mondrian, 가중 conformal | 연구별 coverage CI |
| T4.3 | GMWI2·HMP2 점수와 비교 | 표 |
| **G3-v2** | 관문: 모든 보고 수치가 held-out 연구에서 나옴, coverage 보고 | |

### Phase 5 — 전달 (약 2주)
| Task | 내용 | DoD |
|---|---|---|
| T5.1 | CLI/MCP/Analyst 갱신 | smoke 테스트 |
| T5.2 | README v2, 튜토리얼, INPUT_SPEC 최종 | 문서 검토 |
| T5.3 | 원고 v2 초안 (§12) | 협의회 최종 검토 |
| T5.4 | 릴리스 `v2.0.0` | 사용자 승인 후 태그·push |

---

## 11. 위험과 대응
| 위험 | 가능성 | 영향 | 대응 |
|---|---|---|---|
| 신규성 검색에서 E-2/E-3 선행연구 발견 | 중 | 높음 | 기여를 "통합 도구 + 응용 + 검증"으로 재정의, 선행연구 인용 |
| 선종 신호가 약해 재현 실패 | 높음(검정력 약 32%) | 낮음(2차 분석) | 사전등록에 실패도 보고 |
| 공통 흐름이 PPI·항생제·장 정결·빠른 통과가 만든 구성비 인공물 | 중 | 높음 | P01-A8 민감도, "상대 질량 이동"으로만 서술 |
| $f_e$가 종 수준 구강 점수(Manghi 2025)에 더하는 정보가 없음 | 중 | 높음 | P01-A3를 Phase 3 첫 작업으로; 실패 시 방법·재현 원고로 축소 |
| 질병과 연구의 별칭(aliasing) | 중 | 높음 | 연구 내 대비만, 질병당 연구 ≥ 3개 |
| crosswalk 모호성 큼 (예: *P. copri*) | 높음 | 중 | LCA 배치 + 원천 고유 tree 병행 |
| HMC tags 표현형 품질(단위·자유입력) | 높음 | 중 | 정규화 사전 + 범위 검사 + 프로젝트 층화 |
| 계산 시간 초과 | 낮음 | 중 | 해석적 추론, 부분표본, float32 |
| LLM 변환 오류(단위 %·계급 혼합) | 중 | 높음 | 검증기 V-0xx, 사람 승인 단계 |
| 협의회 비용 | 중 | 낮음 | D-01 혼합 방식 |

---

## 12. 원고(manuscript) 함의
- 제목 후보(ADR-001 반영): "Shared and disease-specific lineage transport across gut microbiome diseases: exact tree-Wasserstein decomposition of public metagenomes" (사용자 승인 후 확정).
- 핵심 주장: (1) 정리 E-2/E-3과 공통/특이 분해(LP 무게중심)의 수학·수치 검증, (2) 귀무 보정·잡음 하한·FDR 시뮬레이션, (3) U-00 질병 간 공통 흐름의 연구 내 재현과 종 수준 구강 점수 대비 증분 가치, (4) U-01 사전등록 2차 결과와 U-02 음성 대조, (5) 공개 데이터 변환 규격과 검증기.
- 효과 크기 보고 규칙(ADR-001 §7): PERMANOVA partial R²(연구 부트스트랩 CI), LOSO AUROC(연구별 CI), 상위 응집 clade가 나르는 $W_1$ 비율을 함께 쓰고 "전체로는 작고, 소수 계통에 집중"으로 서술.
- 반드시 쓸 한계: 상대풍부도, 연관성, 공개 metadata 품질, $f_e$의 선행연구 귀속, 배치효과 정책.
- 투고처: *Bioinformatics* (Original Paper) 기본, 대안 *Briefings in Bioinformatics* (v1 계획 계승).

---

## 13. 사용자 결정 필요 사항
| ID | 질문 | 기본값 | 다른 선택의 결과 |
|---|---|---|---|
| D-01 | 협의회 실행 방식 | **확정(2026-11-29)**: §8.2 소집 조건일 때만, 4위원이 선택지 × 열마다 별점 1–5; 헤드라인 같은 방향 안건은 하위 agent 4개(독립성), 방법 세부 안건은 (c) 혼합 | 모든 안건을 agent 4개로 돌리면 세션 비용 증가 |
| D-02 | GTDB release 고정 | **r220으로 변경(권고, 2026-11-29)**: MetaPhlAn 4.2부터 SGB→GTDB 대응 파일이 r220이고 4.3도 같은 계열 `[NEEDS CHECK 4.3 파일]`; r232는 민감도 분석용으로 보관 | r232 유지 시 MetaPhlAn GTDB 출력과 이름 불일치(속 접미사·종 분할) 처리 필요 |
| D-03 | cMD 자료의 주 tree | cMD 원 MetaPhlAn tree(배치율 1.0) + GTDB 민감도 | GTDB 주 tree면 원천 혼합 비교 쉬움, 모호성 처리 필요 |
| D-04 | 원고 헤드라인 활용 사례 | **협의회 결정(2026-11-29, ADR-001, 사용자 승인 대기)**: U-00 질병 간 공통/특이 수송 분해가 헤드라인. U-01 CRC 연속체는 사전등록 2차 분석, U-02 BMI는 보정·음성 대조 | U-01을 헤드라인으로 유지하면 검정력 약 32%, Yachida 2019와 중복, 역인과 비판 위험 |
| D-05 | IBD GMrepo 메가 코호트 처리 | 혼합 프로젝트(11개)만 추론에 사용 | 전체 사용 시 교란 caveat 필수 |
| D-06 | Bristol 순서 구간 | 1–2 / 3–5 / 6–7 | 7단계 그대로 연속 처리 |
| D-07 | 커피 연구(U-06) 포함 여부 | P2(시간 있으면) | 포함 시 쌍대 설계 사례 확보 |

---

## 14. 참고문헌 (DOI는 Crossref 대조 완료; 읽기 범위 표시)
| 문헌 | 링크 | 읽기 범위 |
|---|---|---|
| Evans & Matsen 2012, phylogenetic KR metric, JRSS-B | [doi](https://doi.org/10.1111/j.1467-9868.2011.01018.x) | 일부(arXiv 1005.1699 앞부분) (not read in full) |
| Matsen & Evans 2013, Edge PCA & squash clustering, PLoS ONE | [doi](https://doi.org/10.1371/journal.pone.0056859) | 초록·요약 (not read in full) |
| pplacer/guppy `kr_heat` 문서 | https://matsen.github.io/pplacer/generated_rst/guppy_kr_heat.html | 문서 확인 |
| Lozupone 2007, weighted UniFrac, AEM | [doi](https://doi.org/10.1128/AEM.01996-06) | (not read in full) |
| Chen 2012, generalized UniFrac, Bioinformatics | [doi](https://doi.org/10.1093/bioinformatics/bts342) | (not read in full) |
| Le 2019, tree-sliced Wasserstein, NeurIPS | arXiv:1902.00342 | (not read in full) |
| Sato 2020, unbalanced OT on a tree, NeurIPS | arXiv:2006.02703 | (not read in full) |
| Silverman 2017, PhILR, eLife | [doi](https://doi.org/10.7554/eLife.21887) | (not read in full) |
| Washburne 2017, phylofactorization, PeerJ | [doi](https://doi.org/10.7717/peerj.2969) | (not read in full) |
| Huang 2021, treeclimbR, Genome Biol | [doi](https://doi.org/10.1186/s13059-021-02368-1) | (not read in full) |
| Yekutieli 2008, hierarchical FDR, JASA | [doi](https://doi.org/10.1198/016214507000001373) | (not read in full) |
| Benjamini & Yekutieli 2001, FDR under dependency, Ann Stat | [doi](https://doi.org/10.1214/aos/1013699998) | (not read in full) |
| Phipson & Smyth 2010, permutation p-values | [doi](https://doi.org/10.2202/1544-6115.1585) | (not read in full) |
| Besag & Clifford 1991, sequential Monte Carlo p-values | [doi](https://doi.org/10.1093/biomet/78.2.301) | (not read in full) |
| Knijnenburg 2009, fewer permutations (GPD) | [doi](https://doi.org/10.1093/bioinformatics/btp211) | (not read in full) |
| Freedman & Lane 1983 | [doi](https://doi.org/10.1080/07350015.1983.10509354) | (not read in full) |
| Winkler 2014, permutation inference for GLM | [doi](https://doi.org/10.1016/j.neuroimage.2014.01.060) | (not read in full) |
| DerSimonian & Laird 1986 | [doi](https://doi.org/10.1016/0197-2456(86)90046-2) | (not read in full) |
| Anderson 2001, PERMANOVA | [doi](https://doi.org/10.1111/j.1442-9993.2001.01070.pp.x) | (not read in full) |
| Anderson 2006, PERMDISP, Biometrics (online 2005) | [doi](https://doi.org/10.1111/j.1541-0420.2005.00440.x) | (not read in full) |
| Petersen & Müller 2019, Fréchet regression | [doi](https://doi.org/10.1214/17-AOS1624) | (not read in full) |
| Romano 2019, CQR | arXiv:1905.03222 | (not read in full) |
| Tibshirani 2019, conformal under covariate shift | arXiv:1904.06019 | (not read in full) |
| Nygaard 2016, batch removal & exaggerated confidence, Biostatistics (online 2015) | [doi](https://doi.org/10.1093/biostatistics/kxv027) | (not read in full) |
| Austin 2025, DEBIAS-M, Nat Microbiol | [doi](https://doi.org/10.1038/s41564-025-01954-4) | (not read in full) |
| Gloor 2017, compositional data | [doi](https://doi.org/10.3389/fmicb.2017.02224) | (not read in full) |
| Vandeputte 2017, quantitative microbiome profiling, Nature | [doi](https://doi.org/10.1038/nature24460) | (not read in full) |
| Nickols, MaAsLin 3, Nat Methods (Crossref 연도 2026) | [doi](https://doi.org/10.1038/s41592-025-02923-9) | (not read in full) |
| Zhou 2022, LinDA, Genome Biol | [doi](https://doi.org/10.1186/s13059-022-02655-5) | (not read in full) |
| Lin & Peddada 2020, ANCOM-BC, Nat Commun | [doi](https://doi.org/10.1038/s41467-020-17041-7) | (not read in full) |
| Parks, GTDB, NAR (online 2021) | [doi](https://doi.org/10.1093/nar/gkab776) | (not read in full) |
| McDonald, Greengenes2, Nat Biotechnol (online 2023) | [doi](https://doi.org/10.1038/s41587-023-01845-1) | (not read in full) |
| Blanco-Míguez 2023, MetaPhlAn 4, Nat Biotechnol | [doi](https://doi.org/10.1038/s41587-023-01688-w) | (not read in full) |
| Pasolli 2017, curatedMetagenomicData, Nat Methods | [doi](https://doi.org/10.1038/nmeth.4468) | (not read in full) |
| Manghi 2025, cMD3 22,710 metagenomes meta-analysis, Nat Commun | [doi](https://doi.org/10.1038/s41467-025-66888-1) | (not read in full) |
| Muller 2022, microbiome–metabolome collection, npj Biofilms Microbiomes | [doi](https://doi.org/10.1038/s41522-022-00345-5) | (not read in full) |
| Abdill 2023 preprint, Human Microbiome Compendium (Cell 2025 출판 보도) | [doi](https://doi.org/10.1101/2023.10.11.560955) | (not read in full) |
| Yachida 2019, stage-specific CRC microbiome/metabolome, Nat Med | [doi](https://doi.org/10.1038/s41591-019-0458-7) | (not read in full) |
| Wirbel 2019, CRC meta-analysis, Nat Med | [doi](https://doi.org/10.1038/s41591-019-0406-6) | (not read in full) |
| Thomas 2019, CRC cross-cohort, Nat Med | [doi](https://doi.org/10.1038/s41591-019-0405-7) | (not read in full) |
| Kim 2020, adenoma fecal metabolome, mBio | [doi](https://doi.org/10.1128/mbio.03186-19) | (not read in full) |
| Sinha 2016, CRC microbiota–metabolome, PLoS ONE | [doi](https://doi.org/10.1371/journal.pone.0152126) | (not read in full) |
| Asnicar 2021, PREDICT 1, Nat Med | [doi](https://doi.org/10.1038/s41591-020-01183-8) | (not read in full) |
| Goodrich 2014, human genetics shape the gut microbiome, Cell | [doi](https://doi.org/10.1016/j.cell.2014.09.053) | (not read in full) |
| Poyet 2019, BIO-ML, Nat Med | [doi](https://doi.org/10.1038/s41591-019-0559-3) | (not read in full) |
| Mars 2020, IBS multi-omics, Cell | [doi](https://doi.org/10.1016/j.cell.2020.08.007) | (not read in full) |
| Vandeputte 2015/2016, stool consistency, Gut | [doi](https://doi.org/10.1136/gutjnl-2015-309618) | (not read in full) |
| Falony 2016, population-level variation, Science | [doi](https://doi.org/10.1126/science.aad3503) | (not read in full) |
| Valles-Colomer 2019, neuroactive potential, Nat Microbiol | [doi](https://doi.org/10.1038/s41564-018-0337-x) | (not read in full) |
| Lloyd-Price 2019, IBD multi-omics (HMP2), Nature | [doi](https://doi.org/10.1038/s41586-019-1237-9) | (not read in full) |
| Chang 2024, GMWI2, Nat Commun | [doi](https://doi.org/10.1038/s41467-024-51651-9) | (not read in full) |
| Boscaini 2026, habitual coffee intake, Nat Commun | [doi](https://doi.org/10.1038/s41467-026-71264-8) | 프로젝트 문서(일부) |
| HLRMDB, NAR (online 2025) | [doi](https://doi.org/10.1093/nar/gkaf1152) | 초록 |
| Tong 2023, OT-CFM (v1 선택 확장) | arXiv:2302.00482 | (not read in full) |

---

## 부록 A. `verify_v2_identities.py`
§7.1 표의 수치를 만든 스크립트. 무작위 tree를 만들고 (1) 닫힌형식 vs LP 최적수송, (2) 고정효과 OLS = 층화 흐름, (3) 선형성, (4) 보존, (5) 분해, (6) 연속+공변량 보존, (7)(8) 해석적 순열 분산 vs Monte Carlo, (9) 단조성 등호 조건, (10) 부모=자식 합을 검사한다. 의존성: `numpy`, `pot`. 실행: `uv run python docs/v2/verify_v2_identities.py`. Phase 2(T2.11)에서 pytest로 이식한다.

## 부록 B. 용어
| 용어 | 뜻 |
|---|---|
| 수송 흐름(transport flow) $f_e$ | edge $e$ 아래 질량의 두 조성 간 차이 |
| 수송 회귀(transport regression) | edge 질량을 표현형에 회귀한 선형 추정량 계열(E-2) |
| 수송 속도(transport speed) $\kappa$ | 표현형 1단위당 $W_1$ = 회귀계수 부호측도의 KR 노름 |
| 단조성(monotonicity) $M$ | 경로 끝점 거리 / 경로 길이 |
| 응집도(coherence) $C_v$ | 부모 흐름 크기 / 자식 흐름 크기 합 |
| MCSC | 최대 응집 유의 clade(서술적 요약 단위) |
| LCA pendant | 최소공통조상(lowest common ancestor) 노드에 붙인 길이 0 가상 잎 |
| LOSO | leave-one-study-out 평가 |

## 부록 C. 측정값 재현 명령 (요약)
| 측정값 | 명령/파일 |
|---|---|
| 배치 질량 비율 0.717 | `processed/gmrepo_gtdb_species_v1/alignment/placement_qc_per_sample.tsv`의 `placed_fraction` 중앙값 |
| 혼합 프로젝트 11/134 | `raw/16s/gmrepo/metadata/gmrepo_microflow_ibd_control_mapping.tsv`에서 `experiment_type != AMPLICON`, `project_id`별 `microflow_label` 집합에 HealthyControl과 CD/UC가 공존 |
| p 하한 동률 수 | `runs/{crc,ibd}_shotgun_multistudy_v1_pilot/transport_flow.parquet`의 `perm_p == min(perm_p)` 개수 |
| 풀링 vs 층화 $r=0.993$ | `processed/crc_shotgun_multistudy_v1/abundance.parquet`, 잎 수준 차이 벡터 상관 |
| 부재 분류군 질량 | 같은 표에 `closed_form_log_center` 재현 적용 |
| GTDB 이름 | `raw/gtdb/latest/bac120_taxonomy_r232.tsv` grep |

— 끝 —
