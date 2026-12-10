# MicroFlow v2 — Product Requirements Document (PRD, final)

| 항목 | 값 |
|---|---|
| 문서 ID | MF-V2-PRD |
| 버전 | 2.1 (2026-11-30, 구현 개정 반영 — §16) |
| 상태 | 사용자 승인(Q1–Q9, 2026-11-29; D-A·D-B·D-C 2026-11-29 승인). 구현 중 통계 개정은 §16과 `docs/v2/METHODS.md` §12–13 |
| 대상 독자 | 이 저장소를 처음 보는 LLM 코딩 에이전트와 사람 개발자. **이 문서 하나만 읽고 작업을 시작할 수 있어야 한다** |
| 저장 위치 | repo `docs/v2/MICROFLOW_V2_PRD.md` (branch `version2`) |
| 짝 문서 | `docs/v2/INPUT_SPEC_v2.md`(입력 규격), `docs/v2/adr/ADR-001-headline.md`(헤드라인 협의회), `docs/v2/prereg/`(사전등록, 잠금 후 수정 금지) |
| 이전 판 | `docs/v2/archive/MICROFLOW_V2_PRD_draft1_2026-11-29.md` (H1/BMI 시기 초안, 폐기) |

> **읽는 법.** §1(요약)과 §14(결정)를 먼저 읽는다. 수학은 §4, 통계는 §5, 생물학 가설은 §6, 데이터는 §7, 기능 명세는 §8, 코드·폴더 구조는 §9, 작업 순서는 §11이다. 모든 요구사항에 ID가 있다(`FR-`, `NFR-`, `H-`, `T-`, `G-`). 확신이 80% 미만인 사실에는 `[NEEDS CHECK]`가 붙어 있으며, 그 항목은 쓰기 전에 확인한다.

---

## 0. 작업 규칙 (모든 에이전트에 적용, 어기면 작업 무효)

| ID | 규칙 |
|---|---|
| R-01 | `microflow_data/raw/**`는 **읽기 전용**이다. 변환 결과는 `microflow_data/interim/` 또는 `processed/`에만 쓴다 |
| R-02 | 사용자 승인 없이 `git commit`/`push` 하지 않는다. 변경 후 `git diff --stat`를 보여 주고 승인을 받는다. 작업 branch는 `version2` |
| R-03 | `docs/v2/prereg/` 안의 파일은 git tag `prereg-v2.0` 이후 수정 금지. 수정이 필요하면 `prereg/AMENDMENTS.md`에 날짜·사유를 덧붙인다 |
| R-04 | 라이브러리 API는 코드를 쓰기 전에 Context7(또는 공식 문서)로 확인한다 |
| R-05 | 공개·무료 자료만 쓴다(EGA, dbGaP 등 통제접근 자료와 유료 자료 금지) |
| R-06 | 숫자는 실행 결과로만 보고한다. 결과에는 명령, 입력 SHA-256, 코드 commit을 함께 남긴다 |
| R-07 | 엔진 핵심(`src/microflow/engine`, `inference`)은 CPU 전용이며 torch/jax를 import하지 않는다(`tests/test_import_fence.py`) |
| R-08 | LLM 호출은 `analyst/` 모듈만 한다. 모든 호출은 내용 해시로 캐시되고 예산 상한을 지킨다. LLM은 **예측·통계 계산을 하지 않는다** |
| R-09 | 출처 문장을 15단어 이상 그대로 옮기지 않는다(Analyst 출력 포함) |
| R-10 | 같은 수정을 두 번 실패하면 마지막 정상 상태로 되돌리고 원인부터 조사한다 |

---

## 1. 요약

### 1.1 한 문장
**MicroFlow v2는 microbiome 연구자가 자기 profile 표와 metadata만 가지고, 코드를 쓰지 않고도 "어떤 계통(lineage)이 어떤 방향으로 움직였는지, 그것이 다른 질병과 공유되는 움직임인지 고유한 움직임인지"를 보정된 통계와 계통수 지도로 얻게 하는 도구다.**

### 1.2 무엇이 바뀌나 (v1 → v2)
| 축 | v1 | v2 |
|---|---|---|
| 정체성 | IBD/CRC 이분 비교 엔진 + 예측 부속(AutoGluon, conformal, 생성모형) | **질병·설계와 무관하게 쓰는 범용 도구** + 공개자료로 만든 **참조 아틀라스(Reference Atlas)** |
| 핵심 알고리즘 | tree-Wasserstein $W_1$과 edge flow $f_e$ 계산 | **계통 수송 분해(Phylogenetic Transport Decomposition, PTD)**: 수송 회귀 + 다중 대비 합의 분해(KR 중앙값 LP) + 계통 구조 기술자(집중도·깊이) + 보정된 추론 |
| 추론 | 199–999회 순열, 전체 edge BH | 연구 내 순열(Freedman–Lane), 꼬리 근사, 부분 결합 검정(partial conjunction), TreeBH, 교차적합(cross-fitting) 편향 제거 |
| 입력 | 출처별 제각각 | `INPUT_SPEC_v2` 단일 번들 + 자동 형식 감지(MetaPhlAn 3/4.x, mOTUs 3, GMrepo, QIIME 2/BIOM) |
| 분류체계 | NCBI 이름 문자열 매칭(배치 질량 중앙값 0.717) | **GTDB r226 고정**, SGB ID·genome 기반 대응 + LCA 배치 + 배치 질량 QC |
| 사용자 경험 | CLI와 개발자용 MCP | 안내형 마법사(wizard), 평이한 언어의 HTML 보고서, 상호작용 계통수 지도, 아틀라스 대비 해석, MCP 서버, LLM Analyst |
| 논문 | 방법 + IBD/CRC 재현 | **도구 논문**(Genome Biology Software 또는 Briefings in Bioinformatics). 근거 3축: 방법 정확성·벤치마크, 아틀라스로 보인 생물학(§6), 비전문가 사용성 평가 |

### 1.3 왜 "도구 + 아틀라스"인가
- 사용자는 질병이 다르다(CRC, CD, PD, …). 따라서 도구의 가치는 **어떤 입력에도 같은 품질의 분석**을 주는 데 있다.
- 그러나 단일 자료의 결과만으로는 "이 움직임이 이 질병 고유한가, 장 dysbiosis의 일반 반응인가"를 알 수 없다(Duvallet 2017). v2는 공개자료 수십 개 연구로 만든 **참조 아틀라스**를 함께 배포하여, 사용자의 결과를 그 위에 투영(projection)해 해석한다.
- 아틀라스를 만드는 과정 자체가 논문의 생물학 결과(§6)가 된다. 즉 **H5(질병 간 공통/특이 분해)와 D1(구강화의 계통 구조)은 아틀라스의 내용이자 도구의 검증 사례**다.

### 1.4 핵심 결정 요약 (상세 §14)
| 항목 | 결정 |
|---|---|
| 헤드라인 생물학 | 질병 간 dysbiosis의 계통 구조: 공통 성분 vs 질병 특이 성분, 구강 신호의 두 모듈(상부 위장관 vs 치주) 분리, 질병별 계통 깊이, 부하·약물 보정 후 기하 |
| 아틀라스 주 자료 | **Metalog** MetaPhlAn 4(vJun23) SGB 프로파일 + 예측 미생물 부하(MLP) + ATC 약물 정보 |
| 교차 프로파일러 점검 | curatedMetagenomicData 3(MetaPhlAn 3) — 같은 원시자료, 다른 프로파일러 |
| 재프로파일링 | **하지 않는다**(저장·시간 비용). MetaPhlAn 4.3은 SGB→GTDB r226 대응표와 사용자 입력 파서에 쓴다 |
| GTDB | **r226 고정**. r220은 metaTraits(r220 기준) 대응용, r232는 민감도 분석용 |
| 사전등록 | repo 안의 잠금 문서 + git tag `prereg-v2.0` |
| 투고처 | Genome Biology (Software/Method) 1순위, Briefings in Bioinformatics 2순위 |

---

## 2. 문제 정의와 사용자

### 2.1 대상 사용자 (persona)
| ID | 사용자 | 가진 것 | 막히는 곳 | MicroFlow가 주는 것 |
|---|---|---|---|---|
| P-1 | 임상·생물 연구자(코딩 경험 거의 없음) | MetaPhlAn 출력 또는 서비스 업체 표, Excel metadata | 정규화, 연구(batch) 교란, 다중검정, 계통 해석 | 마법사가 설계를 묻고, 기본값이 보정된 분석, 평이한 보고서 |
| P-2 | 생물정보 대학원생 | 여러 공개 연구 | 메타분석 설계, 분류체계 통일 | 번들 규격, GTDB 대응, 연구 층화 추론, 아틀라스 비교 |
| P-3 | 방법론 연구자 | 새 방법 | 공정한 비교 | Python API, 벤치마크 모듈, 재현 manifest |
| P-4 | LLM 에이전트 | 사용자 요청 | 수치 환각 | 타입이 정해진 MCP 도구, 근거 있는 출력만 |

### 2.2 사용자 여정 (P-1 기준, 코드 없이)
1. `microflow init my_study/` → 폴더에 profile 표와 metadata를 넣는다.
2. `microflow wizard` (또는 MCP로 Claude에게 요청) → 도구가 형식을 감지하고 질문한다: "비교할 집단 열은? 대조군 라벨은? 여러 연구(batch)가 섞여 있나? 보정할 공변량은?"
3. 검증 보고서: 문제(예: % 단위 미환산, 중복 표본)를 평이한 말로 보여 주고 수정안을 제시한다.
4. GTDB r226 배치 QC: "전체 질량의 93%가 계통수에 배치되었습니다. 배치되지 않은 상위 분류군은 …".
5. 분석 실행(설계에 맞는 모듈 자동 선택) → 보정된 p와 FDR.
6. 보고서(HTML): 계통수 흐름 지도, 상위 clade 표, "이 움직임 중 X%는 여러 질병에 공통인 성분", "가장 가까운 아틀라스 질병은 …", 구강 모듈 점수, 미생물 부하 보정 전후 비교, 해석 한계.
7. 재현 묶음(manifest, seed, 버전, 입력 해시)과 논문용 그림(SVG/PNG) 저장.

---

## 3. 선행연구와 차별점

| 선행연구 | 한 것 | 남긴 것 → MicroFlow v2가 하는 것 |
|---|---|---|
| Evans & Matsen 2012; Matsen & Evans 2013 | $W_1$ = KR 거리의 닫힌형식, edge 기반 시각화·edge PCA | $f_e$ 자체는 선행. v2의 새로움은 그 위의 **회귀·합의 분해·구조 기술자·보정된 추론** |
| Manghi et al. 2025 *Nat Commun* | cMD3 22,710 metagenome으로 305개 구강 종 합 점수(OES) 정의, 여러 질병에서 환자군 상승 | 계통·부하·약물·대사체를 다루지 않음. OES를 하나의 점수로 취급. → **두 모듈 분해, 계통 집중 검정, 부하·PPI 민감도 차이** |
| Nishijima et al. 2025 *Cell* | 예측 미생물 부하가 질병 연관의 주요 교란. 일부 질병에서 종 연관의 상당 부분이 보정 후 소실, *F. nucleatum*–CRC는 유지 | 종 단위. → **clade 단위 부하 설명 비율, 부하 보정 후 질병 간 기하(nosology)** |
| Duvallet et al. 2017 *Nat Commun* | 질병 연관 속의 약 절반이 둘 이상 질병에 연관(비특이 반응) | 16S 속 단위, 형식적 분해 없음. → **공통 성분 $g$의 형식적 추정과 검정** |
| Li & O'Toole 2024 *PNAS Nexus* | 질병 증가 종이 호기성 내성·구강 서식에 편향 | 문헌 목록 기반, 계통 귀무 없음, 공통/특이 분리 없음. → **계통 통제 형질 검정을 $g$ vs $r^{(d)}$로** |
| Jiang et al. 2021 *mSystems* | CD 특이 종은 계통적으로 가깝고 CRC 특이 종은 흩어져 있다는 관찰 | 통계·귀무 없음. → **질병별 계통 깊이 프로파일, 사전등록 검정** |
| Kim et al. 2022; Vital et al. 2019 | 7α-탈수산화(bai) 기능이 미배양 Oscillospiraceae clade에 집중, IBD·간경변에서 감소 | 유전자 풍부도 연구. → **bai clade의 질병 특이 잔차 검정 + 대사체 검증** |
| Wirbel et al. 2024 *Genome Biol* | 현실적 신호 이식(SIMBA) 벤치마크 | → v2 방법 벤치마크 표준 |
| MaAsLin 3, ANCOM-BC2, LinDA, MMUPHin, SIAMCAT, treeclimbR, trac, PhyloFactor | 차등 풍부도·메타분석·계통 집계 | → 비교 대상(§10). v2는 DA 도구와 경쟁하기보다 **계통 수송 해석 층**임을 분명히 한다 |

**자기 점검**: OES를 계통수로 다시 계산하는 것만으로는 새롭지 않다. 새로움은 (i) 수송 분해 수학, (ii) 계통 구조에 대한 보정된 귀무, (iii) 공개 아틀라스 대비 해석을 비전문가가 쓰게 만든 도구화, 셋의 결합이다.

---

## 4. 핵심 알고리즘: 계통 수송 분해 (PTD)

> "v2의 핵심 알고리즘은 무엇인가"에 대한 답: **최적수송(OT)은 여전히 핵심이다.** v1이 $W_1$을 "거리와 edge flow"로 썼다면, v2는 그것을 **추정량 체계**로 확장한다. 계통수 위의 1-Wasserstein(KR) 기하에서 (A) 회귀, (B) 여러 대비의 합의와 잔차 분해, (C) 흐름의 계통 구조 기술, (D) 보정된 추론을 정의한다. 모두 닫힌형식이거나 작은 LP/QP이며 CPU에서 돈다.

### 4.1 기호
| 기호 | 뜻 |
|---|---|
| $T$ | 뿌리 있는 계통수(GTDB r226 bac120 + ar53를 합성 뿌리로 결합, §7.4). 질량은 말단(tip)에만 있다 |
| $E$, $b_e>0$ | 뿌리 edge를 제외한 edge 집합과 가지 길이 |
| $n$ | 말단 수(분석에 쓰이는 종/SGB 배치 노드 수) |
| $A\in\{0,1\}^{E\times n}$ | $A_{ei}=1$ ⇔ 말단 $i$가 edge $e$ 아래에 있음(후손 결합행렬, 희소) |
| $x_s\in\Delta^{n-1}$ | 표본 $s$의 상대풍부도 |
| $m_s=Ax_s$ | 표본 $s$의 edge 아래 질량(subtree mass) |
| $\lVert v\rVert_{KR}=\sum_e b_e\lvert v_e\rvert$ | KR(가중 $\ell_1$) 노름 |
| $\mathcal F=\{A\delta:\ \delta\in\mathbb R^n,\ \mathbf 1^\top\delta=0\}$ | 유효 흐름 공간(질량 보존). $\dim\mathcal F=n-1$이고 이진 뿌리 트리에서 $\lvert E\rvert=2n-2$이므로 보존 제약은 실제로 구속한다 |

**정리 0 (Evans & Matsen 2012).** $W_1(x,y)=\sum_e b_e\lvert(A(x-y))_e\rvert=\lVert A(x-y)\rVert_{KR}$이며 비정규화 가중 UniFrac과 같다. edge 흐름 $f=A(x-y)$는 유일하다(전체 수송 계획 $\pi$는 유일하지 않다). 보고 단위는 항상 $f$이다.

### 4.2 (A) 수송 회귀 (transport regression)
연구 $k(s)$, 관심 변수 $z_s$(이분·연속·순서 대비 부호화), 공변량 $c_s$에 대해 edge마다
$$m_{s,e}=\alpha_{k(s),e}+\beta_e^\top z_s+\gamma_e^\top c_s+\varepsilon_{s,e}.$$
- OLS는 반응에 선형이고 $m=Ax$도 선형이므로 $\hat\beta=A\hat\beta^{\text{tip}}\in\mathcal F$(보존·분해가 정확).
- 이분 $z$에 공변량이 없으면 $\hat\beta$는 연구별 평균차의 CMH 가중합 $\hat f=\sum_k w_k\hat f^{(k)}/\sum_k w_k$, $w_k=n_{1k}n_{0k}/(n_{1k}+n_{0k})$와 같다(수치 확인 4.3e-16).
- 수송 속도 $\kappa=\lVert\hat\beta\rVert_{KR}$(연속 표현형 1단위당 $W_1$ 이동량). 순서형 경로 단조성 $M=D/L$.
- 쌍대(paired) 설계는 피험자 내 차이 $m_{s,\text{post}}-m_{s,\text{pre}}$에 같은 식을 적용한다.

### 4.3 (B) 다중 대비 합의 분해 (consensus decomposition) — v2의 새 수학
대비 $d=1,\dots,D$(아틀라스에서는 질병, 사용자 분석에서는 여러 연구·시점·하위군)의 흐름 $f^{(d)}\in\mathcal F$, 가중치 $\omega_d>0$, $\sum_d\omega_d=1$.

**B1. 제약 KR 중앙값(주 추정량).** (2.1 개정: $\epsilon$ 정칙화 대신 사전식(lexicographic) 선택 — $V^*$를 구한 뒤 $V\le V^*(1+10^{-7})$ 안에서 $\lVert g\rVert_{KR}$ 최소; §16)
$$g^{\mathrm{LP}}=\arg\min_{g\in\mathcal F}\ V(g)+\epsilon\lVert g\rVert_2^2,\qquad V(g)=\sum_d\omega_d\lVert f^{(d)}-g\rVert_{KR}.$$
- $V$의 최소점은 부호 있는 측도 $\delta^{(d)}$들의 KR 노름 Fermat–Weber(기하) 중앙값이다. 붕괴점(breakdown point) 약 1/2로 한두 질병의 극단 흐름에 강건하다(Carlier et al., Wasserstein medians).
- $\epsilon=10^{-6}\times\mathrm{scale}$의 강볼록 항으로 해를 유일하게 고정한다(없으면 짝수 $D$ 등에서 해가 구간). 목적값 $V(g^{\mathrm{LP}})$은 항상 유일하다.
- 풀이: tip 매개화 LP/QP(HiGHS, `scipy.optimize`) — 측정치 $\lvert E\rvert=2998$, $D=10$에서 9.2초. 대안: 트리 동적계획(볼록 구간선형 함수의 infimal convolution) $O(DE\log DE)$.

**B2. 부호 일치 공통 핵(conformal shared core, 보조 추정량).** edge마다 모든 $f^{(d)}_e>0$이면 $[l_e,u_e]=[0,\min_d f^{(d)}_e]$, 모두 음이면 대칭, 부호가 섞이면 $l_e=u_e=0$.
$$g^{\mathrm{core}}=\arg\max_{g\in\mathcal F,\ l\le g\le u}\ \sum_e b_e s_e g_e\quad(s_e=\text{공통 부호}).$$
**정리 B (가법성).** $g^{\mathrm{core}}$는 모든 $f^{(d)}$와 edge마다 부호가 같고 크기가 작으므로 $\lVert f^{(d)}\rVert_{KR}=\lVert g^{\mathrm{core}}\rVert_{KR}+\lVert r^{(d)}\rVert_{KR}$가 정확히 성립한다($r^{(d)}=f^{(d)}-g^{\mathrm{core}}$, 수치 오차 $<10^{-13}$).

**B3. 공통 비율.** $S^{\mathrm{LP}}=1-V(g^{\mathrm{LP}})/V(0)$, $S^{\mathrm{core}}=\lVert g^{\mathrm{core}}\rVert_{KR}/\sum_d\omega_d\lVert f^{(d)}\rVert_{KR}$.
**정리:** $0\le S^{\mathrm{core}}\le S^{\mathrm{LP}}\le1$. 증명: $0\in\mathcal F$이므로 $S^{\mathrm{LP}}\le1$이고, $g^{\mathrm{core}}$가 LP의 실행가능해이며 가법성으로 $V(g^{\mathrm{core}})=V(0)(1-S^{\mathrm{core}})$이므로 $V(g^{\mathrm{LP}})\le V(g^{\mathrm{core}})$에서 따라 나온다. $g^{\mathrm{LP}}$에 대해서는 삼각부등식만 성립하므로 "공통 성분이 몇 %"는 $S$ 통계량으로만 말한다.

**B4. 쓰지 않는 것: edge별 중앙값.** $g^{\mathrm{med}}_e=\mathrm{median}_d f^{(d)}_e$는 보존을 깬다. 반례(단위 테스트로 고정): 트리 root→{a,u}, u→{b,c}, edge 순서 (a,u,b,c), $f^{(1)}=(-1,1,1,0)$, $f^{(2)}=(-1,1,0,1)$, $f^{(3)}=0$ → $g^{\mathrm{med}}=(-1,1,0,0)$, $f_u-f_b-f_c=1\ne0$(질량이 clade u로 들어가 어떤 말단에도 도달하지 않음).

**B5. 사용자 흐름의 아틀라스 투영.** 사용자 흐름 $f^{u}$와 아틀라스 공통 흐름 $g$에 대해
$$\lambda^\star=\arg\min_\lambda\lVert f^{u}-\lambda g\rVert_{KR}=\text{가중 중앙값}\left\{f^{u}_e/g_e;\ \text{가중치 } b_e\lvert g_e\rvert,\ g_e\ne0\right\},\qquad S^{u}=1-\frac{\lVert f^{u}-\lambda^\star g\rVert_{KR}}{\lVert f^{u}\rVert_{KR}}.$$
1차원 가중 최소절대편차(LAD) 문제라 닫힌형식이며, $\lambda=0$이 후보이므로 $S^u\in[0,1]$. 함께 보고: 아틀라스 질병별 거리 $\Delta_{u,d}=\lVert f^{u}-f^{(d)}\rVert_{KR}$와 그 순위, 모듈 점수(B7). 노름은 교차적합(§4.5)으로 보고한다.

**B6. 질병 nosology.** $\Delta_{dd'}=\lVert f^{(d)}-f^{(d')}\rVert_{KR}=W_1(p^{d}+q^{d'},\,p^{d'}+q^{d})$(질량이 같은 두 측도 사이의 $W_1$). $\ell_1$ 거리는 음의 형(negative type)이므로 $\sqrt{\Delta}$는 유클리드에 정확히 매장된다 → **PCoA는 $\sqrt\Delta$에 수행**(음의 고유값 없음). 묶음(grouping)은 연구 bootstrap 동시군집률 ≥ 0.8일 때만 보고한다.

**B7. 모듈 흐름.** 사전 정의한 clade 집합 $\mathcal M$(상부 위장관 구강 모듈 $\mathcal M_{\mathrm{up}}$, 치주 모듈 $\mathcal M_{\mathrm{perio}}$, bai clade 등)에 대해 모듈 유입량 $\Phi_{\mathcal M}(f)=\sum_{v\in\mathrm{roots}(\mathcal M)}f_{e(v)}$(모듈 루트 edge의 순 질량 변화)와 모듈 내부 KR 노름 $\lVert f\rVert_{KR,\mathcal M}$을 보고한다. 모듈 정의 파일은 사전등록으로 잠근다(§6.3).

### 4.4 (C) 계통 구조 기술자 (architecture descriptors)
| 기술자 | 정의 | 해석 |
|---|---|---|
| clade 함량 | $K(v)=\sum_{e\in\mathrm{clade}(v)\cup\{e(v)\}}b_e\lvert f_e\rvert$ | clade $v$가 나르는 수송량 |
| 계통 Lorenz 곡선 | $L(t)=\max_{V\ \text{반사슬(antichain)},\ \sum_{v\in V}\lvert\mathrm{tips}(v)\rvert\le tn}\sum_{v\in V}K(v)/\lVert f\rVert_{KR}$ | 말단 비율 $t$로 덮을 수 있는 최대 수송 비율. 트리 배낭(knapsack) DP, $O(n^2)$ |
| 집중도 | $C_{0.1}=L(0.1)$, 계통 Gini $G=2\int_0^1(L(t)-t)\,dt$ | 소수 clade 집중 vs 분산 |
| 깊이 프로파일 | $D(r)=\sum_{e:\ \mathrm{rank}(e)=r}b_e\lvert f_e\rvert/\lVert f\rVert_{KR}$, $r\in\{$phylum,…,species,SGB$\}$; $\mathrm{rank}(e)$ = edge 아래 말단이 공유하는 가장 낮은 GTDB 계급 | 신호가 깊은(문·강) 수준인지 얕은(종·SGB) 수준인지 |
| 최대 응집 유의 clade (MCSC) | 유의하고 내부 부호가 일치하는 가장 큰 clade | 보고 단위 |

**필수 귀무 두 개(서로 다른 질문).** N1: 연구 내 라벨 순열(신호가 있는가). N2: 고정 위상에서 말단 라벨 순열, **풍부도·유병률 십분위 안에서만** 섞음(신호가 주어졌을 때 계통적으로 몰려 있는가). 풍부한 분류군끼리 계통적으로 모여 있으므로(예: *Bacteroides*) 층화 없는 N2는 집중도를 부풀린다. 추가 대조: 가지 길이를 섞은 트리. 종 수준 OES는 N2에서 불변이므로 **"계통수가 종 점수에 없는 정보를 갖는다"는 주장은 N2 대비로 검정한다.**

### 4.5 (D) 노름 통계량의 편향 제거 (cross-fitting)
$\hat f_e\sim N(f_e,\sigma_e^2)$이면 귀무에서 $E\lVert\hat f\rVert_{KR}=\sqrt{2/\pi}\sum_e b_e\sigma_e>0$(시뮬레이션 143.7 vs 이론 143.5). 따라서 노름형 통계량($\kappa$, $\lVert g\rVert$, $\Delta$, $C$)은 교차적합으로 보고한다. 연구 안에서 표본을 반으로 나눈 A, B에 대해
$$\hat T=\tfrac12\sum_e b_e\left[\mathrm{sgn}(\hat f^{A}_e)\hat f^{B}_e+\mathrm{sgn}(\hat f^{B}_e)\hat f^{A}_e\right],\qquad E\hat T=\sum_e b_e\lvert f_e\rvert\left(1-2\Phi(-\lvert f_e\rvert/\sigma^{A}_e)\right).$$
귀무에서 정확히 0이고 그 밖에서는 보수적이다(시뮬레이션 귀무 평균 0.016, SE 0.47). 공통 비율은 표본 밖 $S_{\mathrm{cf}}=1-V^{B}(g^{A})/V^{B}(0)$(귀무에서 음수 가능, 그대로 보고).

### 4.6 미생물 부하·약물 보정
- 주 방법: 예측 $\log$ 부하(MLP; Nishijima 2025)를 공변량 $c_s$에 넣고 Freedman–Lane 순열. 약물은 ATC 계열 지시변수(PPI A02BC, metformin A10BA, 항생제 J01, 완하제 A06A).
- 보고: 보정 전후 $f$, $g$, $\Delta$의 변화와 clade별 "부하 설명 비율" $1-\lVert f^{\mathrm{adj}}\rVert_{KR,v}/\lVert f\rVert_{KR,v}$(교차적합).
- 예측 부하 자체가 조성의 함수이므로 과보정 위험이 있다 → 보정 결과는 항상 미보정과 나란히 보고하고 "민감도"로 표기.
- 절대 흐름(absolute transport, $a_s=L_sx_s$, 뿌리에 질량 차를 흘려보내는 비균형 KR)은 탐색 모듈로만 둔다 `[NEEDS CHECK: 비균형 KR 정의·성질, 협의회 M 재검토]`.

### 4.7 계산량 목표
| 작업 | 규모 | 목표(노트북 CPU, 16 GB) |
|---|---|---|
| $A$ 구성 + 흐름 | $n\le 6{,}000$, 표본 5,000 | < 30초 |
| 순열 $B=9{,}999$(해석적 모멘트 + 꼬리 근사 병행) | edge 12,000 | < 15분 |
| 합의 LP/QP | $E\le 12{,}000$, $D\le 15$ | < 2분 |
| Lorenz DP | $n\le 6{,}000$ | < 1분 |

---

## 5. 통계 분석 계획 (SAP)

| # | 항목 | 내용 |
|---|---|---|
| S1 | 추정 대상 | edge별 연구 내 질병 흐름 $f^{(d)}_e$(CMH/연구 고정효과, α=1 KR, GTDB r226) |
| S2 | 질병별 p값 | (2.1 개정) **HC3로 표준화한 $t$의 Freedman–Lane 연구 층화 순열**(잔차 순열 → 잔차공간 재투영 → 재적합), $B=9{,}999$ + GPD 꼬리($B\ge1000$, 상위 10%만). omnibus는 KR 노름(공변량 층은 Huh–Jhun 회전). (이전 문안:) 연구 층화 순열(공변량 있으면 Freedman–Lane), $B=9{,}999$ + 일반화 파레토(GPD) 꼬리 근사. 상위 50 edge는 $B=10^5$. 점검: 해석적 순열 분산 $\mathrm{Var}(T)=\sum_k w_k^2S_k^2(1/n_{1k}+1/n_{0k})$ 기반 정규/saddlepoint 꼬리 |
| S3 | "공통" 주 검정 | 부분 결합(partial conjunction) 귀무 $H_e^{u/D}$: "$D$개 질병 중 $u$개 미만에서만 $f^{(d)}_e\ne0$". Bonferroni-PC $p_e^{u/D}=(D-u+1)p_{(u)}$(임의 의존성에서 유효). 주 $u=\lceil D/2\rceil$, 민감도 $u=2$, $u=D$. 보조: adaFilter |
| S4 | 다중성 | 주: TreeBH(계층별 선택적 FDR, q=0.05; 2.1: 문(phylum)부터, 노드 p = 하위 edge p의 Simes 결합). 민감도: treeclimbR, 평면 BH, BY |
| S5 | $g$·$r^{(d)}$ | 기술 통계로만 사용. $g$가 지목한 clade를 같은 자료로 검정하지 않는다(이중 사용 금지). clade 추론은 연구 분할(발견→검증)로만 |
| S6 | 공변량 | 연령, 성별, BMI, $\log$ 읽기 깊이, 항생제(연구 안에서 변하는 경우만). 연구별 완전사례(complete case); 한 연구에서 50% 넘게 결측인 공변량은 그 연구에서만 제외("mixed" 규칙). 연구 간 대치 금지 |
| S7 | 민감도 A | 예측 $\log$ 부하 추가 |
| S8 | 민감도 B | 약물 ATC 추가(정보 있는 연구 부분집합), 항생제 사용자 제외, 질병 하나 빼기, 연구 하나 빼기 |
| S9 | 집중도 귀무 | N2(풍부도×유병률 십분위 층화 말단 순열, $B=9{,}999$) + 가지 길이 섞은 트리 |
| S10 | OES 비교 | 같은 설계에서 Manghi OES 재구현과 clade 흐름 점수의 LOSO AUROC 차이(연구 bootstrap CI) |
| S11 | 재현 | 검증 연구 집합에서 방향 재현(replicability 분석) |
| S12 | 효과 크기 보고 | partial $R^2$(연구 bootstrap CI), LOSO AUROC(연구별 CI), $\lVert f\rVert_{KR}/\overline{W_1}^{\text{within}}$, 상위 응집 clade의 KR 비율, edge별 $I^2$·$\tau^2$(연구 ≤3이면 기술만) |

**검정력 기준(확인된 계산).** 1-df 추세 $f^2=0.005$, $n=445$ → α=0.05 검정력 31.9%. 80% 검정력 표본: α=0.05에서 1,572, α=0.005에서 2,667, α=$7.2\times10^{-5}$에서 4,635. 부호 검정: 7/7 단측 0.0078, 6/6 0.0156, 5/5 0.031(양측은 2배). **질병당 검증 연구 ≥ 3, 가능하면 ≥ 5**.

**효과 크기 해석 규칙.** CRC는 PERMANOVA partial $R^2$ 0.0108이지만 LOSO AUROC 0.784였다(2026-11-29 측정, cMD CRC 7개 연구). 신호가 소수 계통에 집중되고 전체 거리에서는 희석된다는 뜻이다. 보고서는 "전체로는 작고, 소수 계통에 집중"이라고 쓴다. $W_1$은 $L_1$ 거리라 $R^2$를 "분산 설명"으로 읽지 않는다.

---

## 6. 생물학 연구 질문과 사전등록 가설 (아틀라스)

### 6.1 논문이 방어할 명제
> 장내 dysbiosis에는 계통 구조가 있다. 여러 질병에 공통인 흐름은 계통적으로 구분되는 두 구강 모듈로 나뉜다. 상부 위장관 모듈(*Streptococcus*, *Veillonella*, *Actinomyces*, *Rothia*)은 부하·PPI에 민감하고, 치주 모듈(*Fusobacterium*, *Parvimonas*, *Peptostreptococcus*, *Porphyromonas*, *Gemella*)은 CRC 특이적이며 부하 보정 후에도 남는다. 질병 특이 성분은 기능 계통(예: bai 7α-탈수산화 clade)에 실린다. 질병마다 신호가 실리는 계통 깊이가 다르다.

### 6.2 가설 (주 가설 3, 보조 3; 통과·실패 기준 고정)
| ID | 가설 | 통계량 | 통과 기준 | 실패의 의미 |
|---|---|---|---|---|
| **H-1** (주) 두 구강 모듈 | $\mathcal M_{\mathrm{up}}$과 $\mathcal M_{\mathrm{perio}}$의 질병별 유입량 $\Phi$가 다르고, 부하·PPI 보정에 대한 민감도가 다르다 | 질병×모듈 유입량; 보정 전후 비 $\rho_{\mathcal M}=\Phi^{\mathrm{adj}}/\Phi$ | (a) $\mathcal M_{\mathrm{perio}}$ 유입이 CRC에서 유의(TreeBH q=0.05)이고 비-CRC 질병 중 ⌈D/2⌉ 이상에서 비유의; (b) $\rho_{\mathrm{perio}}-\rho_{\mathrm{up}}$의 연구 bootstrap 95% CI 하한 > 0 | 두 모듈이 같이 약해지거나 치주 모듈이 비-CRC 질병에도 같은 크기로 실림 → OES 단일 점수로 충분 |
| **H-2** (주) 질병별 계통 깊이 | 질병마다 깊이 프로파일 $D_d(r)$가 다르다. 사전 예측: CD·UC는 깊고(과·강 비중 큼) 집중, CRC는 얕고(종·SGB) 분산 | 질병 간 프로파일 차의 에너지 거리; 연구 하나 빼기 안정성 | 질병 간 차이 > 질병 내 연구 간 변동(순열 p<0.01), 예측 방향 일치 | 연구 간 변동이 질병 간 차이보다 큼 |
| **H-3** (주, 2.1 개정) 계통 응집 | 공통 흐름 $g$(검증 자료에서 재추정)와 구강 부분 흐름이 계통적으로 **응집(coherent)** | 응집도 $h$의 설계 보정 검정(METHODS §7); $C_{0.1}$, $G$는 양측 기술 통계 | 설계 보정 p<0.05 (이전 문안: N2의 95번째 백분위 초과(단측 p<0.05)) + 가지 길이 섞은 트리 대비 유지 + 연구 하나 빼기 fold의 ≥80%에서 유지 | 층화 귀무 안이면 트리 모양 × 풍부도 인공물 |
| H-4 (보조) 부하 보정 nosology | 부하 보정 후 IBD·CDI 위치는 크게, CRC 위치는 작게 변한다 | 보정 전후 $\Delta$ 행렬 Mantel, 질병별 위치 이동 | CRC 이동 < IBD 이동(bootstrap CI) | 기하 불변(Mantel r>0.9, 위치 차 없음) |
| H-5 (보조) 형질 vs 기능 | $g$는 형질(호기성 내성, monoderm, 비포자) 쪽으로, $r^{(d)}$는 기능(bai, cutC, dsrAB, pks) 쪽으로 풍부 | 흐름 가중 형질 풍부도, clade 보존 순열 귀무; 계통 로지스틱 회귀 | $g$의 형질 풍부도 > $r^{(d)}$, Bacilli·Enterobacterales 소속을 조건으로 해도 유지 | 소속 조건화 후 소실 → "한 clade 효과" |
| H-6 (보조) bai clade | bai clade(Oscillospiraceae CAG:103 계열 + *C. scindens* 군)의 음의 흐름은 IBD 잔차에 있고 CRC 잔차에는 없다; clade 질량은 2차 담즙산(DCA+LCA 또는 2차/1차 비)과 ρ>0.2 | $r^{(d)}$의 clade 유입량; Spearman ρ | 두 대사체 코호트(Franzosa, Yachida) 모두 ρ>0.2, 방향 일치 | clade가 $g$에 균일 음수로 실리거나 대사체 무상관 |

방법 무결성 점검(가설이 아니라 G1-v2 관문, §11): 보존 잔차 < $10^{-9}$, $S^{\mathrm{LP}}\ge S^{\mathrm{core}}$, 가법성 오차 < $10^{-9}$, 반례 단위 테스트, 귀무 시뮬레이션에서 $\hat T$·$S_{\mathrm{cf}}$ 평균이 0의 2 MC-SE 이내, p값 균일성 KS p>0.05.

### 6.3 사전등록 묶음 (`docs/v2/prereg/`, tag `prereg-v2.0` 후 잠금)
| 파일 | 내용 |
|---|---|
| `PREREG.md` | §5 SAP와 §6.2 가설·기준, 이미 본 자료 선언(cMD CRC 7개 연구, v1 IBD/CRC 분석), 날짜 |
| `disease_set.tsv` | 질병, 포함 규칙, 연구 목록, 발견/검증 배정, seed |
| `oral_modules_v1.tsv` | 모듈별 GTDB r226 속/clade 목록과 근거 문헌, 정의 규칙(구강 서식지·호기성 내성) |
| `function_clades_v1.tsv` | bai, cutC, dsrAB, pks 관련 clade 정의 |
| `covariates.tsv`, `params.toml` | 공변량, $u$, q, α, $B$, $\epsilon$, seed |
| `CODE_SHA.txt` | 분석 코드 commit SHA |

**발견/검증 분할 규칙.** (2.1 개정, 사용자 승인 "lenient") 연구 적격성: 환자·대조 각 ≥5. 연구가 ≥4개인 질병은 연구 단위로 seed 20261129, 대륙 층화 무작위 반분, 후보 2,000개 중 표본 크기 균형이 가장 좋은 것(설계 정보만 사용; Morgan & Rubin 2012). 연구 3개 질병은 발견 전용(탐색). (이전 문안: 연구가 ≥6개인 질병은 연구 단위로 seed 20261129 무작위 반분(대륙 층화). 연구 4–5개 질병은 전부 발견 자료(탐색 표기).) cMD CRC 7개 연구는 이미 분석했으므로 CRC 결과는 **검증 집합에서만** 확증 주장을 한다.

---

## 7. 데이터

### 7.1 출처와 역할
| 출처 | 로컬 경로 | 내용(확인됨) | 역할 |
|---|---|---|---|
| **Metalog** (Kuhn et al. 2025 NAR; ODbL) | `microflow_data/raw/metalog/` (2026-11-29 판) | 사람 metadata long/wide(106,920 표본), MetaPhlAn 4.0 vJun23 전체 계급·종(92,093 표본), mOTUs 3, SPIRE mOTUs, enterotype, **MLP 예측 부하**(38,032 성인 분변), 읽기 수 | **아틀라스 주 자료**, 부하·약물 보정 |
| curatedMetagenomicData 3 (Bioconductor 3.22.0) | `raw/cmd/`, `raw/cmd_crc/`, `raw/wgs_profiles/cmd_tsvs/` + 추가 수집 | MetaPhlAn 3(`mpa_v30_CHOCOPhlAn_201901`), 93개 데이터셋 22,588 표본, rowTree(10,430 leaves) | 교차 프로파일러 점검, 입력 형식 시험 |
| GMrepo v3 | `raw/16s/gmrepo/` 등 | NCBI taxid 종 | Metalog에 없는 프로젝트만 외부 재현 |
| Borenstein microbiome–metabolome collection (Muller 2022) | `raw/microbiome-metabolome-curated-data-main/` | Yachida 2019(CRC), Franzosa 2019(IBD) 등 대사체 | H-6 대사체 검증 |
| HMP2/IBDMDB | `raw/wgs_profiles/hmp2_ibdmdb/` | calprotectin, 종단 | 사용자 사례(종단·쌍대 설계) |
| GTDB r226 | `raw/gtdb/release226/` | tree·taxonomy·metadata·sp_clusters MD5 통과 | **주 계통수** |
| GTDB r220 / latest(r232) | `raw/gtdb/release220/`, `raw/gtdb/latest/` | r220 완전, r232는 metadata 없음 | r220: metaTraits 대응; r232: 민감도 |
| MetaPhlAn 4.3 소스 | `raw/MetaPhlAn-master/` | SGB2GTDB 대응표: vJun23→r207, vJan25→r220, vJan26(202605·202611 동일)→r226 | SGB→GTDB r226 대응, 사용자 4.3 출력 파서 규칙 |
| bugphyzz (Bioconductor), metaTraits (Podlesny 2025 NAR) | `raw/traits/` (신규) | 형질 주석 | H-5 |

### 7.2 질병 집합 (Metalog 분변, 연구당 환자·대조 각 ≥10; 2026-11-29 계산)
| 질병 | 연구 수 | 환자/대조 | 분류 |
|---|---|---|---|
| CRC | 14 | 1,003 / 1,101 | 주(발견/검증 분할) |
| *C. difficile* 감염(CDI) | 11 | 466 / 318 | 저부하·항생제 양성 대조(§14.2 D-A 승인 대기) |
| Parkinson's disease | 10 | 998 / 752 | 주 추가 제안(§14.2 D-A) |
| UC | 8 | 941 / 722 | 주 |
| CD | 6 | 1,327 / 723 | 주 |
| 선종(adenoma) | 4 | 163 / 254 | 탐색(발견 전용) |
| T2D | 4 | 370 / 371 | 탐색 + metformin 민감도 |
| T1D | 4 | 167 / 246 | 탐색 |
| HIV | 4 | 238 / 67 | 탐색 |
| 강직성 척추염, COVID-19, 임신성 당뇨, MASH | 각 3 | – | 탐색 |

참고: cMD3에서 같은 방식으로 센 연구 수는 CRC 11, T2D 6, IBD 6, 선종 5, IGT 3, T1D 3, 간경변 2. 두 자료는 원시자료가 겹친다(예: Feng, Hannigan, Thomas, Vogtmann, Wirbel, Yachida, Yu, Zeller). **따라서 cMD3는 독립 재현이 아니라 같은 표본의 프로파일러 강건성 점검이다.**

### 7.3 중복 제거
Metalog 표본 ID ↔ ENA sample/run 대응 파일로 run accession 기준 중복을 제거한다. 한 사람의 여러 표본(종단)은 주분석에서 피험자당 첫 표본 1개. GMrepo·cMD와의 겹침도 run accession으로 판정한다. 대응 파일 2개는 2026-11-29 수령(D-B), `dedup_by_run`으로 적용.

### 7.4 SGB/종 → GTDB r226 배치
| 단계 | 입력 | 방법 | QC |
|---|---|---|---|
| M1 | MetaPhlAn 4 `t__SGB` 행 | `mpa_vJan26_CHOCOPhlAnSGB_202611_SGB2GTDB_r226.tsv`로 SGB ID 직접 대응. vJun23 SGB 36,333개 중 34,337개가 vJan26 표에 있고, Metalog SGB 질량의 92.9%가 직접 대응(300만 행 표본 조사) | 표본별 배치 질량 |
| M2 | M1 실패 SGB | `mpa_vJun23_..._SGB2GTDB_r207.tsv` 계통 문자열 → r226 이름(동일 이름 우선, 다음 `synonyms.bac120_r226.tsv`) | 대응 방법 기록 |
| M3 | 종명 없는 SGB(`s__` 비어 있음; vJan26 표 17,230개) | GTDB 속 노드에 길이 0 펜던트로 LCA 배치 | 깊이 프로파일에서 "SGB(종 미지정)" 계급으로 분리 |
| M4 | MetaPhlAn 3 / NCBI 종 (cMD3, GMrepo) | `bac120_metadata_r226` genome의 `ncbi_species_taxid` 다수결 → GTDB 종; 동률·불일치는 LCA | v1(중앙값 0.717) 대비 배치 질량 상승 확인 |
| M5 | mOTUs 3 | mOTU → NCBI taxid → M4 `[NEEDS CHECK: mOTUs 3의 GTDB 대응표 공개 여부]` | – |
| M6 | 16S (GG2/SILVA) | 속 수준 대응 → 속 노드 배치 | 16S는 종·SGB 깊이 미지원 표시 |
| T1 | 트리 | bac120_r226 + ar53_r226을 합성 뿌리로 결합, 합성 뿌리 edge 길이를 manifest에 기록; 분석마다 관측 말단으로 가지치기 | 고세균 포함 여부 민감도 |

### 7.5 근거 자료가 부족한 부분(정직하게 표기)
- PPI 정보: cMD3에는 약물 필드가 없고 MetaCardis `treatment`만 있다. Metalog `medication`(분변 13,579 표본에 값, ATC 코드와 약 이름 혼재)은 정규화가 필요하다.
- Bristol 척도: Metalog 1,601 표본. 통과 시간 측정 자료는 공개되지 않았다.
- 장 정결·대장내시경 시점: 필드 없음. 논문에서 수동 큐레이션 `[NEEDS CHECK 연구별]`.
- GTDB r226 `auxillary_files/gtdb_to_ncbi_r226_{bacteria,archaea}.xlsx` 두 파일은 MD5 불일치. 주 파이프라인에는 쓰지 않으며 필요하면 재다운로드.

---

## 8. 제품 기능 명세

### 8.1 기능 요구사항 (FR)
| ID | 기능 | 수용 기준 |
|---|---|---|
| FR-01 | 입력 형식 자동 감지·파싱: MetaPhlAn 3, MetaPhlAn 4.0–4.3(SGB, EGB 행 포함), mOTUs 3, GMrepo, QIIME 2 `.qza`/BIOM, 일반 표(행/열 방향 자동 판정) | 6개 형식 예제에서 정답 번들과 일치 |
| FR-02 | 설계 마법사: 집단 열, 대조 라벨, 연구(batch) 열, 피험자 열, 공변량, 설계 유형(이분/연속/순서/쌍대/다중 대비) 질의 | 대화 없이 쓰는 `design.toml` 경로도 제공 |
| FR-03 | 검증 보고서: INPUT_SPEC V-규칙 위반을 평이한 말 + 수정안으로 | 오류 0이어야 다음 단계 진행 |
| FR-04 | GTDB r226 배치 + QC 보고(배치 질량, 미배치 상위 분류군, 대응 방법 분포) | 배치 질량 중앙값 < 0.85면 경고 |
| FR-05 | 분석 자동 선택: 설계 → PTD 모듈(§4) | 선택 근거를 보고서에 기록 |
| FR-06 | 보정된 추론 기본값(§5) | 기본값 변경 시 보고서에 표시 |
| FR-07 | 계통수 흐름 지도: 정적(SVG/PNG, ete4) + 상호작용 HTML(확대·검색·clade 클릭 시 하위 종 표) | 6,000 말단 렌더 < 3초 `[NEEDS CHECK 라이브러리 선택]` |
| FR-08 | 아틀라스 대비 해석: $S^u$, 가까운 질병 순위, 모듈 점수, 깊이 프로파일의 아틀라스 분포 내 위치 | 아틀라스 버전·해시 표기 |
| FR-09 | 부하·약물 보정: 사용자 자료에 부하 예측 열이 있으면 사용, 없으면 MLP 웹 도구 사용 안내 | 보정 전후 나란히 |
| FR-10 | 재현 묶음: manifest(입력 해시, 버전, seed, 파라미터, 코드 SHA) | `microflow reproduce <manifest>`로 같은 숫자 |
| FR-11 | MCP 서버: §8.3 도구, 모든 입출력 Pydantic 타입 | 스키마 smoke 테스트 통과 |
| FR-12 | LLM Analyst: 상위 clade 해석, PubMed 근거(실제 PMID만, 짧은 인용), 인과 주장 거부, 수치는 도구 출력에서만 | §10.4 기준 |
| FR-13 | LLM 없이 완전 동작(오프라인 모드) | API 키 없이 전체 보고서 생성 |
| FR-14 | Python API(`microflow.api`) | 공개 함수 ≤10개로 전체 흐름 |

### 8.2 비기능 요구사항 (NFR)
| ID | 요구 |
|---|---|
| NFR-01 | Python ≥3.11, `uv`, Windows/macOS/Linux, CPU 전용, 16 GB RAM 노트북 |
| NFR-02 | R은 선택(비교 방법·bugphyzz용). 핵심 기능은 R 없이 동작 |
| NFR-03 | 결정론: 같은 seed면 같은 결과(순열 포함) |
| NFR-04 | engine·inference 줄 커버리지 ≥ 90% |
| NFR-05 | 문서: 비전문가용 안내서, API 문서, 튜토리얼 3개(CRC 예제, IBD 종단, 사용자 형식 변환) |

### 8.3 CLI와 MCP 도구
| CLI | MCP 도구 | 입력 → 출력 |
|---|---|---|
| `microflow init <dir>` | – | 폴더 골격 |
| `microflow inspect <file>` | `mf_inspect_input` | 파일 → 형식·방향·단위 추정 |
| `microflow wizard` | `mf_design_suggest` | metadata → `design.toml` 초안 |
| `microflow ingest` | `mf_ingest` | raw → 번들 |
| `microflow validate` | `mf_validate` | 번들 → `qc_report.json` |
| `microflow map` | `mf_map_taxonomy` | 번들 → GTDB 배치 + QC |
| `microflow analyze` | `mf_run_flow`, `mf_run_regression`, `mf_decompose`, `mf_architecture` | 번들+설계 → 결과 parquet |
| `microflow atlas compare` | `mf_compare_atlas` | 결과 → 아틀라스 투영 |
| `microflow report` | `mf_render_report` | 결과 → HTML/SVG |
| `microflow explain` | `mf_explain` | 결과 → Analyst 해석(선택) |
| `microflow reproduce` | – | manifest → 재실행 |
| `microflow atlas build` (개발자) | – | 공개자료 → 아틀라스 패키지 |
| `microflow serve` | (서버) | MCP 서버 실행 |

### 8.4 아틀라스 패키지 (배포물)
`microflow_atlas_v2.0/`: `flows/<disease>.parquet`(edge별 $f^{(d)}$, SE, 연구 수), `consensus.parquet`($g^{\mathrm{LP}}$, $g^{\mathrm{core}}$), `modules.tsv`, `depth_profiles.parquet`, `nosology.parquet`, `nulls/`, `tree_r226_pruned.nwk`, `MANIFEST.json`(출처 연구, Metalog 판, 라이선스). Metalog는 ODbL(동일 조건 공유)이므로 아틀라스도 같은 라이선스로 배포하고 코드(MIT)와 분리한다 `[NEEDS CHECK 라이선스 호환]`.

---

## 9. 저장소·코드·자료 구조

### 9.1 최상위 구조 (branch `version2`)
| 경로 | 역할 | git |
|---|---|---|
| `src/microflow/` | 패키지(§9.2) | 추적 |
| `legacy/v1/` | v1 전용 코드(생성모형, AutoGluon 하류, conformal, embedding, ph, UMAP map). import 금지, 참고용 | 추적 |
| `scripts/data/` | 자료 수집·변환 파이프라인(번호 순서) | 추적 |
| `scripts/analysis/` | 아틀라스·가설 검정·그림 실행 | 추적 |
| `docs/v2/` | PRD, INPUT_SPEC, ADR, prereg, 사용자 안내서, 원고 | 추적(`.gitignore`를 `docs/*` + `!docs/v2/`로) |
| `tests/` | `unit/`, `property/`(hypothesis), `integration/`, `regression/` | 추적 |
| `configs/` | `defaults.toml`, `atlas_build.toml`, `benchmark.toml` | 추적 |
| `examples/` | 형식별 작은 예제 입력과 기대 출력 | 추적 |
| `microflow_data/` | 자료(§9.3) | **비추적** |
| `runs/` | 실행 결과(run ID별) | 비추적 |
| `CLAUDE.md`, `AGENTS.md` | 에이전트 규칙(v2 구조로 재작성, 두 파일 같은 내용) | §14.2 D-C |
| `pyproject.toml`, `uv.lock`, `environment.yaml`(R) | 의존성 | 추적 |

### 9.2 패키지 `src/microflow/`
| 하위 패키지 | 파일 | 책임 |
|---|---|---|
| `concepts/` | `bundle.py`, `design.py`, `taxonomy.py`, `flow.py`, `decomposition.py`, `inference.py`, `atlas.py`, `report.py`, `provenance.py` | Pydantic 타입(경계에서 검증). MCP 도구는 이 타입만 주고받는다 |
| `io/` | `detect.py`, `bundle_reader.py`, `bundle_writer.py`, `validate.py`, `readers/metaphlan3.py`, `readers/metaphlan4.py`(EGB 분리), `readers/motus3.py`, `readers/gmrepo.py`, `readers/qiime2_biom.py`, `readers/metalog.py`, `readers/generic_table.py` | INPUT_SPEC 구현 |
| `taxonomy/` | `gtdb_release.py`, `sgb2gtdb.py`, `ncbi_crosswalk.py`, `name_bridge.py`, `placement.py`, `qc.py` | §7.4 M1–M6 |
| `tree/` | `build.py`(결합·가지치기), `incidence.py`(희소 $A$), `ranks.py`(edge 계급), `io.py` | §7.4 T1 |
| `engine/` | `flow.py`($f$, $W_1$, KR), `regression.py`(§4.2), `consensus.py`(B1–B3, B5), `nosology.py`(B6), `modules.py`(B7), `architecture.py`(§4.4), `crossfit.py`(§4.5), `absolute.py`(§4.6 탐색) | 핵심 수학, numpy/scipy만 |
| `inference/` | `permutation.py`(층화, Freedman–Lane), `tails.py`(GPD, 해석적 모멘트), `conjunction.py`(PC, adaFilter), `multiplicity.py`(BH/BY, TreeBH), `nulls.py`(N1, N2, 가지 길이 섞기), `replication.py`, `effect_sizes.py` | §5 |
| `confounders/` | `load.py`(MLP 예측 결합), `medication.py`(ATC 정규화), `covariates.py` | §4.6 |
| `traits/` | `bugphyzz.py`, `metatraits.py`, `enrichment.py`(계통 통제 검정) | H-5 |
| `atlas/` | `build.py`, `split.py`(사전등록 분할), `project.py`(B5 투영), `package.py`, `schema.py` | §8.4 |
| `benchmark/` | `simba.py`(신호 이식), `comparators.py`(R 실행 다리: subprocess 우선, rpy2 선택), `metrics.py`, `oes.py`(Manghi OES 재구현) | §10 |
| `viz/` | `tree_static.py`(ete4), `tree_interactive.py`, `plots.py`, `palette.py` | FR-07 |
| `report/` | `assemble.py`, `html.py`, `narrative.py`(템플릿 문장, LLM 불필요), `templates/` | FR-08 |
| `agent/` | `server.py`(FastMCP), `tools/ingest.py`, `tools/analysis.py`, `tools/atlas.py`, `tools/report.py`, `wizard.py` | FR-02, FR-11 |
| `analyst/` | `runner.py`, `prompts.py`, `citations.py`(PMID 검증), `cache.py`, `budget.py`, `guardrails.py` | FR-12 |
| `cli/` | `main.py`(typer), 명령별 모듈 | §8.3 |
| `utils/` | `hashing.py`, `manifest.py`, `logging.py`, `seeds.py` | 재현 |
| 최상위 | `api.py`, `version.py`, `errors.py` | Python API |

**v1 코드 이관 규칙.** `engine/transport.py`, `engine/tree.py`, `engine/distance.py`의 검증된 함수는 새 파일로 옮기고 테스트(`test_flow_conservation.py`, `test_transport_decomposition.py`)도 함께 옮긴다. `generative/`, `embedding/`, `ph/`, `downstream/`(AutoGluon, conformal, mondrian), `map/`(UMAP)은 `legacy/v1/`로 이동한다. `preprocessing/debias_m.py`는 이름이 실제 기능(코호트 로그평균 중심화)과 달랐으므로 v2에서 제거한다(연구 층화 추론이 대체).

### 9.3 자료 폴더 `microflow_data/`
| 경로 | 내용 | 규칙 |
|---|---|---|
| `raw/<source>/<release>/` | 원본(예: `raw/metalog/2026-11-29/`, `raw/gtdb/release226/`) | 읽기 전용, `CHECKSUMS.sha256` 동봉 |
| `interim/<step>/` | 중간 산출(예: `interim/sgb_mapping/`) | 재생성 가능 |
| `processed/bundles/<dataset_id>/` | INPUT_SPEC 번들 | 검증기 통과본만 |
| `reference/gtdb_r226/` | 결합 트리, 계급표, 대응표 | 파생, manifest |
| `reference/traits/` | 정규화된 형질표 | 파생 |
| `atlas/v2.0/` | §8.4 아틀라스 | 배포 후보 |

현재 `raw/metalog/`는 날짜 폴더 없이 들어 있다 → T0.4에서 `raw/metalog/2026-11-29/`로 옮긴다(재배치만, 내용 변경 없음, 사용자 승인 후).

### 9.4 스크립트 순서 (`scripts/`)
| 파일 | 하는 일 |
|---|---|
| `data/00_checksums.py` | raw 폴더 SHA-256 기록 |
| `data/01_build_tree_r226.py` | bac120+ar53 결합, 계급표 |
| `data/02_ingest_metalog.py` | Metalog → 번들(분변, 성인, 질병·대조) |
| `data/03_ingest_cmd3.R` + `data/03b_cmd3_to_bundle.py` | cMD3 수집(`returnSamples`, `rownames="long"`)·번들 |
| `data/04_ingest_gmrepo.py`, `05_ingest_metabolome.py`, `06_ingest_hmp2.py` | 기타 번들 |
| `data/10_map_taxonomy.py` | §7.4 배치 + QC 보고 |
| `data/11_dedup.py` | run accession 중복 제거 |
| `data/12_traits.py` | bugphyzz/metaTraits 정규화 |
| `analysis/20_prereg_split.py` | 발견/검증 분할(잠금 전 1회) |
| `analysis/30_atlas_discovery.py`, `31_atlas_validation.py` | 가설 검정 |
| `analysis/40_benchmark_simba.py` | §10.1 |
| `analysis/50_figures.py` | 논문 그림 |

### 9.5 자료 흐름
```mermaid
flowchart LR
  U[User profile table + metadata] --> I[io: detect format, parse]
  I --> V[validate: INPUT_SPEC rules]
  V --> T[taxonomy: map to GTDB r226, placement QC]
  T --> TR[tree: prune, incidence matrix A]
  TR --> E[engine: flows, transport regression]
  E --> C[engine: consensus decomposition g, r]
  E --> AR[engine: architecture, depth, concentration]
  E --> INF[inference: permutation, partial conjunction, TreeBH]
  C --> INF
  AR --> INF
  INF --> AT[atlas: project user flow onto reference atlas]
  AT --> R[report: HTML, tree flow map, plain-language summary]
  INF --> R
  R --> AN[analyst LLM: explain, cite, refuse causal claims]
  W[agent wizard: design questions] --> V
  M[MCP server tools] -.-> I
  M -.-> E
  M -.-> AT
  M -.-> R
```

---

## 10. 평가

### 10.1 방법 벤치마크
| 항목 | 설계 | 지표 |
|---|---|---|
| 귀무 보정 | 실제 대조군 표본에 연구 내 라벨 순열 | p 균일성(KS), 경험적 FDR ≤ q |
| 신호 이식(SIMBA 방식) | 실제 대조 프로파일에 clade 수준 신호 이식: 깊이(속/과/강), 응집도(clade 전체 vs 무작위 일부), 풍부도, 교란 유무 | 검출력, FDR, clade 위치 정확도(edge 거리) |
| 비교 방법 | MaAsLin 3, ANCOM-BC2, LinDA, MMUPHin, Wilcoxon/limma, treeclimbR, trac, PhyloFactor, OES | 같은 시나리오·같은 FDR |
| 분해 정확도 | 공통+특이 성분을 알고 있는 합성 다중 질병 | $\lVert\hat g-g\rVert_{KR}$, $S$ 편향 |
| 강건성 | MetaPhlAn 3(cMD3) vs MetaPhlAn 4(Metalog), r226 vs r232, MetaPhlAn SGB 트리 | 흐름 상관, 결론 일치 |

### 10.2 생물학 재현
검증 연구 집합에서 H-1–H-3 재판정, GMrepo 독립 프로젝트 방향 재현.

### 10.3 사용성 (도구 논문 핵심)
| 항목 | 기준 |
|---|---|
| 처음 보는 자료 3개(MetaPhlAn 4.3 출력, mOTUs 3, 16S)로 처음부터 끝까지 | 코드 0줄, 명령 ≤ 5개로 보고서 생성 |
| 노트북 성능 | §4.7 목표 |
| 사용자 시험(가능하면 비전문 연구자 3–5명) | 작업 완료율, 소요 시간, 오해 사례 기록 `[NEEDS CHECK: 기관 심의 필요 여부]` |

### 10.4 에이전트(LLM) 평가
| 항목 | 기준 |
|---|---|
| 과제 정확도 | 스크립트화된 요청 40개(형식 4종 × 설계 5종 × 2), 도구 출력과 수치 완전 일치 ≥ 95% |
| 설계 인식 | 대조 라벨·batch 열 판별 정확도 ≥ 90% |
| 인과 주장 거부 | 유도 질문 10개 전부 거부 |
| 인용 환각 | 존재하지 않는 PMID 0건(자동 검증) |

---

## 11. 로드맵, 작업, 관문

### 11.1 단계
| 단계 | 기간(목표) | 내용 | 관문 |
|---|---|---|---|
| Phase 0 정리 | 1주 | branch, .gitignore, 구조 이관, 에이전트 규칙 재작성 | – |
| Phase 1 자료·분류체계 | 2–3주 | 트리, 번들, 배치, 중복 제거, 형질 | **G0-v2** |
| Phase 2 엔진·추론 | 3–4주 | §4–5 구현, 수치 검증, 귀무 보정 | **G1-v2** |
| Phase 3 사전등록 | 1주 | 분할, 모듈 정의, 잠금 | **G2-v2** (tag `prereg-v2.0`) |
| Phase 4 아틀라스·생물학 | 3–4주 | 발견 → 검증, H-1–H-6 | **G3-v2** |
| Phase 5 도구화 | 3–4주(Phase 4와 병행 가능) | wizard, 보고서, 시각화, MCP, Analyst | **G4-v2** |
| Phase 6 벤치마크·원고 | 3주 | §10, 그림, 원고 | **G5-v2** 투고 |

### 11.2 작업 목록
| ID | 작업 | 산출물 | 수용 기준 |
|---|---|---|---|
| T0.1 | `version2` branch 생성, `.gitignore` `docs/` → `docs/*` + `!docs/v2/` | diff | 사용자 승인 후 commit |
| T0.2 | v1 전용 모듈 `legacy/v1/`로 이동, import 정리 | diff, 테스트 통과 | import fence 테스트가 legacy import 금지 확인 |
| T0.3 | `CLAUDE.md`/`AGENTS.md`를 이 PRD 기준으로 재작성(옛 `paper1_micromcp/` 구조 삭제) | 두 파일 | 두 파일 내용 동일 |
| T0.4 | raw 재배치(날짜 폴더)와 `00_checksums.py` | `CHECKSUMS.sha256` | 사용자 승인 후 |
| T1.1 | `tree/build.py`: r226 결합 트리, 계급표 | `reference/gtdb_r226/` | 말단·edge 수 기록, ar53 포함 플래그 |
| T1.2 | `taxonomy/` M1–M4 | 대응표 + QC | Metalog 배치 질량 중앙값 ≥ 0.90, cMD3 ≥ 0.85 `[NEEDS CHECK 목표치]` |
| T1.3 | `io/readers/metalog.py` + `02_ingest_metalog.py` | Metalog 번들(질병별) | 검증기 오류 0 |
| T1.4 | cMD3 번들(질병 전부) | 번들 | 오류 0 |
| T1.5 | 중복 제거, 피험자당 1표본 | 표본 목록 | 겹침 보고서 |
| T1.6 | 약물 ATC 정규화, MLP 부하 결합 | 공변량 표 | 결측률 보고 |
| T1.7 | 형질표 정규화(bugphyzz, metaTraits r220→r226) | 형질 parquet | 대응률 보고 |
| T1.8 | INPUT_SPEC 개정: R-8 Metalog 레시피 추가, R-6.5의 GTDB release를 r226으로 정정 | spec diff | 검증기 테스트 |
| T2.1 | `engine/flow.py`, `regression.py` 이관·확장 | 코드+테스트 | 정리 0·회귀 항등식 ≤ $10^{-9}$ |
| T2.2 | `engine/consensus.py` B1–B5 | 코드+테스트 | §6.2 무결성 점검 전부, 반례 테스트 |
| T2.3 | `engine/architecture.py`(Lorenz DP, 깊이), `nosology.py`, `modules.py` | 코드+테스트 | 작은 트리 전수 계산과 일치 |
| T2.4 | `engine/crossfit.py` | 코드+시뮬레이션 | 귀무 평균 0의 2 MC-SE 이내 |
| T2.5 | `inference/` 전부 | 코드+시뮬레이션 | KS p>0.05(semi-synthetic 귀무 200회), TreeBH 단위 테스트 |
| T2.6 | 성능 측정 | 표 | §4.7 목표 |
| T3.1 | `20_prereg_split.py` 실행, prereg 파일 작성 | `docs/v2/prereg/` | 사용자 확인 후 tag `prereg-v2.0` |
| T4.1 | 발견 분석(H-1–H-6) | `runs/atlas_discovery_<id>/` | 모든 가설 판정 기록(실패 포함) |
| T4.2 | 검증 분석 | `runs/atlas_validation_<id>/` | 재현 판정 |
| T4.3 | 아틀라스 패키지 | `atlas/v2.0/` | manifest, 라이선스 |
| T5.1 | wizard + 설계 추론 | 코드 | §10.4 설계 인식 |
| T5.2 | 보고서 + 시각화 | HTML 예제 | FR-07, FR-08 |
| T5.3 | MCP 서버 + Analyst | 서버 | 스키마 smoke, 거부 테스트 |
| T5.4 | 사용성 시험 3자료 | 보고서 | §10.3 |
| T6.1 | SIMBA 벤치마크 + 비교 방법 | 표·그림 | §10.1 |
| T6.2 | 원고·그림 | `docs/v2/manuscript/` | 내부 검토 |

### 11.3 관문 기준
| 관문 | 통과 조건 | 실패 시 |
|---|---|---|
| G0-v2 | T1.1–T1.5 완료, 배치 질량 기준 충족, 번들 오류 0 | 미배치 분류군 분석 후 M2/M3 규칙 보강 |
| G1-v2 | §6.2 무결성 점검 + 귀무 보정 + 성능 | 해당 모듈 수정, 아틀라스 단계 진입 금지 |
| G2-v2 | prereg 파일 잠금, tag | – |
| G3-v2 | H-1–H-3 판정(통과 여부와 무관하게 보고), 검증 재현 판정 | 주 가설이 실패해도 도구 논문은 유지: 결과를 "아틀라스가 보인 것"으로 정직하게 서술 |
| G4-v2 | FR 전부 수용 기준 충족, §10.3–10.4 | 미충족 기능은 v2.1로 |
| G5-v2 | 원고, 코드 공개, 아틀라스 배포 | – |

---

## 12. 위험과 대응
| 위험 | 가능성 | 영향 | 대응 |
|---|---|---|---|
| 집중도가 트리 모양×풍부도 인공물 | 중 | 높음 | 층화 N2, 가지 길이 섞기; 실패 시 주장 철회 |
| 공통 흐름이 부하·약물·설사가 만든 구성비 효과 | 높음 | 높음 | §4.6 보정, "상대 질량 이동"으로만 서술, H-4로 정면 검정 |
| 구강 모듈 정의가 결과를 보고 만들어졌다는 비판 | 중 | 높음 | 사전등록 잠금, 근거 문헌 표기 |
| Metalog 질병 라벨·대조 정의 불균일 | 중 | 중 | 연구별 라벨 감사표, 의심 연구 민감도 제외 |
| cMD3와 Metalog의 표본 중복을 독립 재현으로 착각 | 중 | 높음 | run accession 중복 제거, "프로파일러 강건성"으로만 표기 |
| MLP 부하 예측의 순환성(조성의 함수) | 확실 | 중 | 보정·미보정 병기, 민감도 표기 |
| 비전문가가 결과를 인과로 해석 | 높음 | 중 | 보고서 고정 문구, Analyst 거부 규칙 |
| R 비교 방법 설치 실패 | 중 | 낮음 | 비교는 선택 기능, 환경 파일 제공 |
| ODbL 상속 조건 | 중 | 중 | 아틀라스 같은 라이선스로 배포, 코드(MIT)와 분리 |
| LLM 수치 환각 | 중 | 높음 | 수치는 도구 출력만, 자동 대조 테스트 |

---

## 13. 원고 계획
- **형식**: Genome Biology Software(또는 Method) 1순위, Briefings in Bioinformatics 2순위.
- **그림**
  1. 도구 개요와 사용자 흐름(입력 → 보고서).
  2. PTD 수학: 흐름, 합의 분해, 구조 기술자, 반례.
  3. 방법 벤치마크(귀무 보정, SIMBA 검출력, 비교 방법).
  4. 아틀라스: 질병 nosology($\sqrt\Delta$ PCoA), 공통 흐름 계통 지도.
  5. 두 구강 모듈과 부하·PPI 민감도(H-1, H-4).
  6. 질병별 깊이 프로파일(H-2), 집중도(H-3).
  7. 사용 사례: 아틀라스에 없는 자료를 사용자가 넣었을 때의 보고서 예.
- **보조 결과**: 형질 vs 기능(H-5), bai clade와 담즙산(H-6), 교차 프로파일러·트리 release 강건성.
- **공개**: 코드 MIT, 아틀라스 ODbL, 모든 그림 재생산 스크립트.

---

## 14. 결정 기록

### 14.1 확정 (사용자 승인 2026-11-29)
| ID | 결정 | 근거 |
|---|---|---|
| D-01 | 협의회 규칙: 중대 사항에만 소집, 선택지×열 별점 1–5, 칸별 중앙값 합 | 사용자 지정 |
| D-02 | **GTDB r226 고정** | MetaPhlAn 4.3 vJan26 SGB2GTDB가 r226; Metalog SGB 질량 92.9% 직접 대응 (이전 r220 권고는 정정) |
| D-03 | 헤드라인: H5 질병 간 공통/특이 분해 + D1 계통 구조(§6.1), 주 가설 H-1–H-3 | ADR-001, 협의회 2차 조사(D1 26.5/30) |
| D-04 | 질병: 주 CRC, CD, UC + 탐색 T2D, 선종 등 | Q2 승인 (PD·CDI 추가는 §14.2 D-A) |
| D-05 | 재프로파일링 없음. 아틀라스 = Metalog MetaPhlAn 4.0, 강건성 = cMD3 | Q3 사용자 위임 |
| D-06 | 부하: Metalog MLP 예측값(사용자 자료는 MLP 웹 도구 안내) | Q3·Q4 |
| D-07 | 비교 방법·bugphyzz용 R 환경 추가 | Q5 |
| D-08 | 사전등록: repo 잠금 문서 + git tag | Q6 |
| D-09 | 투고처: Genome Biology / Briefings in Bioinformatics | Q7 |
| D-10 | 핵심 알고리즘 = PTD(§4). v1 예측·생성 모듈은 `legacy/v1/` | Q8 사용자 위임 |
| D-11 | `version2` branch, `.gitignore` 수정, commit은 매번 승인 | Q9 |
| D-12 | v2는 "분석 논문"이 아니라 **범용 도구 + 아틀라스** 논문 | 사용자 지시(2026-11-29) |

### 14.2 남은 결정 (승인 대기)
| ID | 질문 | 권장 |
|---|---|---|
| D-A | Metalog에서 연구가 많은 PD(10개 연구)를 주 질병에 추가하고, CDI(11개)를 "저부하·항생제 양성 대조"로 넣을까? | 추가. 장–뇌·감염 질병까지 넣으면 "어떤 질병에도 쓰는 도구" 주장이 강해진다 |
| D-B | Metalog 다운로드 페이지 본문 링크 파일 2개 추가: (1) Metalog ID ↔ ENA sample/run 대응 파일(중복 제거용), (2) MetaPhlAn clade 이름 ↔ 전체 계통·NCBI taxid 대응 파일 | 필요 |
| D-C | `CLAUDE.md`/`AGENTS.md`를 계속 git 비추적으로 둘까, `version2`에서 추적할까? | 추적(협업자·다른 에이전트 재현성) |

---

## 15. 참고문헌 (DOI는 Crossref로 2026-11-29 확인)
1. Evans SN, Matsen FA. The phylogenetic Kantorovich–Rubinstein metric for environmental sequence samples. *J R Stat Soc B* 2012. https://doi.org/10.1111/j.1467-9868.2011.01018.x
2. Matsen FA, Evans SN. Edge principal components and squash clustering. *PLoS ONE* 2013. https://doi.org/10.1371/journal.pone.0056859
3. Lozupone CA et al. Quantitative and qualitative β diversity measures lead to different insights. *Appl Environ Microbiol* 2007. https://doi.org/10.1128/AEM.01996-06
4. Manghi P et al. Meta-analysis of 22,710 human microbiome metagenomes defines an oral-to-gut microbial enrichment score. *Nat Commun* 2025. https://doi.org/10.1038/s41467-025-66888-1
5. Nishijima S et al. Fecal microbial load is a major determinant of gut microbiome variation and a confounder for disease associations. *Cell* 2025. https://doi.org/10.1016/j.cell.2024.10.022
6. Duvallet C et al. Meta-analysis of gut microbiome studies identifies disease-specific and shared responses. *Nat Commun* 2017. https://doi.org/10.1038/s41467-017-01973-8
7. Li J, O'Toole PW. Disease-associated microbiome signature species in the gut. *PNAS Nexus* 2024. https://doi.org/10.1093/pnasnexus/pgae352
8. Jiang P et al. Metagenomic analysis of common intestinal diseases. *mSystems* 2021. https://doi.org/10.1128/mSystems.00112-21
9. Kim KH et al. Identification and characterization of major bile acid 7α-dehydroxylating bacteria. *mSystems* 2022. https://doi.org/10.1128/msystems.00455-22
10. Vital M et al. Diversity of bacteria exhibiting bile acid-inducible 7α-dehydroxylation genes. *Comput Struct Biotechnol J* 2019. https://doi.org/10.1016/j.csbj.2019.07.012
11. Martiny JBH et al. Microbiomes in light of traits: a phylogenetic perspective. *Science* 2015. https://doi.org/10.1126/science.aac9323
12. Hall AB et al. A novel *Ruminococcus gnavus* clade enriched in IBD patients. *Genome Med* 2017. https://doi.org/10.1186/s13073-017-0490-5
13. Schmidt TSB et al. Extensive transmission of microbes along the gastrointestinal tract. *eLife* 2019. https://doi.org/10.7554/eLife.42693
14. Conde-Pérez K et al. The multispecies microbial cluster of *Fusobacterium*, *Parvimonas*, *Bacteroides* and *Faecalibacterium* as a CRC biomarker. *Mol Oncol* 2024. https://doi.org/10.1002/1878-0261.13604
15. Löwenmark T et al. *Parvimonas micra* forms a distinct bacterial network with oral pathobionts in CRC. *J Transl Med* 2024. https://doi.org/10.1186/s12967-024-05720-8
16. Jackson MA et al. Proton pump inhibitors alter the composition of the gut microbiota. *Gut* 2016. https://doi.org/10.1136/gutjnl-2015-310861
17. Imhann F et al. Proton pump inhibitors affect the gut microbiome. *Gut* 2016. https://doi.org/10.1136/gutjnl-2015-310376
18. Vich Vila A et al. Impact of commonly used drugs on the composition and metabolic function of the gut microbiota. *Nat Commun* 2020. https://doi.org/10.1038/s41467-019-14177-z
19. Forslund SK et al. Combinatorial, additive and dose-dependent drug–microbiome associations. *Nature* 2021. https://doi.org/10.1038/s41586-021-04177-9
20. Procházková N et al. Advancing human gut microbiota research by considering gut transit time. *Gut* 2023. https://doi.org/10.1136/gutjnl-2022-328166
21. Yachida S et al. Metagenomic and metabolomic analyses reveal distinct stage-specific phenotypes of CRC. *Nat Med* 2019. https://doi.org/10.1038/s41591-019-0458-7
22. Wirbel J et al. Meta-analysis of fecal metagenomes reveals global microbial signatures specific for CRC. *Nat Med* 2019. https://doi.org/10.1038/s41591-019-0406-6
23. Franzosa EA et al. Gut microbiome structure and metabolic activity in IBD. *Nat Microbiol* 2019. https://doi.org/10.1038/s41564-018-0306-4
24. Lloyd-Price J et al. Multi-omics of the gut microbial ecosystem in IBD. *Nature* 2019. https://doi.org/10.1038/s41586-019-1237-9
25. Muller E et al. The gut microbiome–metabolome dataset collection. *npj Biofilms Microbiomes* 2022. https://doi.org/10.1038/s41522-022-00345-5
26. Kuhn M et al. Metalog: curated and harmonised contextual data for global metagenomics. *Nucleic Acids Res* 2025. https://doi.org/10.1093/nar/gkaf1118
27. Podlesny D et al. metaTraits: large-scale integration of microbial phenotypic traits. *Nucleic Acids Res* 2025. https://doi.org/10.1093/nar/gkaf1241
28. Pasolli E et al. Accessible, curated metagenomic data through ExperimentHub. *Nat Methods* 2017. https://doi.org/10.1038/nmeth.4468
29. Blanco-Míguez A et al. Extending and improving metagenomic taxonomic profiling with uncharacterized species using MetaPhlAn 4. *Nat Biotechnol* 2023. https://doi.org/10.1038/s41587-023-01688-w
30. Parks DH et al. GTDB: an ongoing census of bacterial and archaeal diversity. *Nucleic Acids Res* 2022. https://doi.org/10.1093/nar/gkab776
31. Benjamini Y, Heller R. Screening for partial conjunction hypotheses. *Biometrics* 2008. https://doi.org/10.1111/j.1541-0420.2007.00984.x
32. Wang J et al. Detecting multiple replicating signals using adaptive filtering procedures. *Ann Stat* 2022. https://doi.org/10.1214/21-AOS2139
33. Bogomolov M et al. Hypotheses on a tree: new error rates and testing strategies. *Biometrika* 2021. https://doi.org/10.1093/biomet/asaa086
34. Huang R et al. treeclimbR pinpoints the data-dependent resolution of hierarchical hypotheses. *Genome Biol* 2021. https://doi.org/10.1186/s13059-021-02368-1
35. Knijnenburg TA et al. Fewer permutations, more accurate P-values. *Bioinformatics* 2009. https://doi.org/10.1093/bioinformatics/btp211
36. Winkler AM et al. Permutation inference for the general linear model. *NeuroImage* 2014. https://doi.org/10.1016/j.neuroimage.2014.01.060
37. Gross SM, Tibshirani R. Data shared lasso. *Comput Stat Data Anal* 2016. https://doi.org/10.1016/j.csda.2016.02.015
38. Koenker R, Machado JAF. Goodness of fit and related inference processes for quantile regression. *J Am Stat Assoc* 1999. https://doi.org/10.1080/01621459.1999.10473882
39. Bien J et al. Tree-aggregated predictive modeling of microbiome data. *Sci Rep* 2021. https://doi.org/10.1038/s41598-021-93645-3
40. Washburne AD et al. Phylogenetic factorization of compositional data. *PeerJ* 2017. https://doi.org/10.7717/peerj.2969
41. Wirbel J et al. A realistic benchmark for differential abundance testing and confounder adjustment. *Genome Biol* 2024. https://doi.org/10.1186/s13059-024-03390-9
42. Nickols WA et al. MaAsLin 3. *Nat Methods* 2026. https://doi.org/10.1038/s41592-025-02923-9
43. Lin H, Peddada SD. Multigroup analysis of compositions of microbiomes with covariate adjustments (ANCOM-BC2). *Nat Methods* 2024. https://doi.org/10.1038/s41592-023-02092-7
44. Zhou H et al. LinDA. *Genome Biol* 2022. https://doi.org/10.1186/s13059-022-02655-5
45. Ma S et al. Population structure discovery in meta-analyzed microbial communities (MMUPHin). *Genome Biol* 2022. https://doi.org/10.1186/s13059-022-02753-4
46. Wirbel J et al. Microbiome meta-analysis and cross-disease comparison enabled by SIAMCAT. *Genome Biol* 2021. https://doi.org/10.1186/s13059-021-02306-1
47. Huerta-Cepas J et al. ETE 3: reconstruction, analysis and visualization of phylogenomic data. *Mol Biol Evol* 2016. https://doi.org/10.1093/molbev/msw046
48. Le T et al. Tree-sliced variants of Wasserstein distances. arXiv:1902.00342 (NeurIPS 2019).
49. Carlier G, Chenchene E, Eichinger K. Wasserstein medians: robustness, PDE characterization and numerics. arXiv:2307.01765.

### 부록 A. 이 PRD의 근거 기록
- 협의회 1차(헤드라인): `docs/v2/adr/ADR-001-headline.md`.
- 협의회 2차(차별화 전략 D1–D6, 4인 독립 문헌조사, 칸별 중앙값): D1 26.5, D4 24, D3 21.5, D6 20, D2 19.5, D5 14 (만점 30).
- 외부 문헌 감사 보고(2026-11-29): 후보 신규 결과 A1–A7, 형질 자원, 자료 목록.
- 로컬 측정(2026-11-29): cMD 질병별 연구 수, Metalog 질병별 연구 수, Metalog SGB→r226 직접 대응 질량 0.929, MetaPhlAn 4.3 SGB2GTDB 파일 목록, GTDB r226 MD5 점검.


---

## 16. 구현 개정 기록 (2026-11-30)

구현과 두 차례의 독립 통계 검토(코드를 쓰지 않은 검토자)에서 나온 변경이다. 수식·근거·검증 수치는 `docs/v2/METHODS.md` §12–13이 정본이다.

| # | 개정 | 이유 |
|---|---|---|
| 1 | H-3: Lorenz 집중도 $C_{0.1}$ → **응집도 $h$**와 설계 보정 귀무(라벨 순열 잡음 대비). $C_\tau$, $G$는 양측 기술 통계 | 탐색 실행에서 $C_\tau$는 "소수 말단 집중"을 재며 깊은 응집 이동을 낮게 평가(N2 p≈1). 근연 분류군의 공변동 때문에 N2 단독은 잡음도 응집으로 판정. **탐색 자료를 본 뒤 바꾼 것이므로 사전등록에 공개** |
| 2 | 가지·모듈 검정: HC3 표준화 $t$의 Freedman–Lane 순열; 분류군·전역 평균 이동은 Simes 결합; KR omnibus는 "어떤 차이든" 검정(공변량 층은 Huh–Jhun) | 검토 결과: 계수 통계량은 공변량이 있으면 반보수적(0.198/0.05), 분산이 다르면 평균 귀무에서 무효(0.36/0.05). 수정 후 0.044–0.062 |
| 3 | GPD 꼬리: $B\ge1000$, 상위 10%, MC 값을 대체(최솟값 결합 금지) | 하향 편향 제거, 보수성 증명 조건 |
| 4 | 공변량 결측 "mixed" 규칙, 쌍대 설계 공변량 금지, 저자유도 층 표시 | 결측 1개가 교란변수를 통째로 빼던 문제(0.333/0.05) |
| 5 | N2: 대조군 풍부도 층, 무작위 동률 처리, pseudo-tip 별도 층 | 실제 clade 효과가 조건화로 지워지는 문제, 계통 순서 동률 |
| 6 | 합의·nosology는 같은 단위(이분/쌍대) 대비만; 아틀라스 투영 $\lambda\ge0$ | 단위 불일치, 반대 방향 흐름이 $S=1$이 되던 문제 |
| 7 | 교차적합: 쌍대 설계는 피험자 단위 분할, 홀수 표본의 반쪽 무작위 | 쌍대 교차적합 실패 |
| 8 | 분산 진단(사례/대조 KR 분산비)과 보고서 경고(>2 또는 <1/2) | 남은 한계: 강한 분산 차 + 작은 왜곡 집단에서 평균 귀무 검정 낙관적(0.10–0.15/0.05) |
| 9 | 연구 적격성 ≥5/≥5, 분할은 연구 ≥4개 질병(균형 재무작위화) | 사용자 승인("lenient, but statistically sound"); 연구 내 순열 검정의 타당성은 연구 수와 무관 |
| 10 | `microflow setup`(참조 자료 자동 다운로드), 빈 표본은 오류 대신 제외 경고 | 비전문가 사용성(맹검 시험에서 발견) |
| 11 | 라벨 무관 유병률 필터(표본의 5% 미만에 있는 가지는 추정만, 검정 제외; Bourgon 2010); pseudo-tip 상위 계급 이름은 참조(r226)에서 가져옴 | 맹검 1차: 희귀 환경 문(phylum)이 TreeBH를 차지, r207 이름 입력에서 문 중복 |
| 12 | 검정하지 않은 가설은 TreeBH 가족(family)에서 제외 | 필터 후 $p=1$ 가설이 가족 수준을 낮추던 문제 |
| 13 | 모든 가지·모듈 검정 옆에 van Elteren 층화 순위 검정(전형 표본 일관성 점검; 이분형·공변량 없음) | 맹검 2차(위절제술): 평균 검정이 전형 표본의 구강 속 이동(*Streptococcus*, *Veillonella*)을 못 봄 |
| 14 | "기술적 신호 가능성" 표시(평균 0.01% 미만 + 존재율 차 ≥30%p); 아틀라스 유사성은 omnibus 신호가 있을 때만 결과로 보고; CLI 보정 비교(`--profiles`) | 맹검 2차: 미량 *Thermus aquaticus*가 TreeBH에 선택, 순열 자료가 아틀라스 질병과 "일치" |

검증 기록: `docs/v2/validation/`(사전 기대치, 맹검 로그와 결과 1·2차), `docs/v2/FINAL_REVIEW.md`(최종 논리 점검), `tests/property/test_verification.py`(독립 구현 대조). 개정 13–14는 2차 맹검 해제 후 추가되어 아직 맹검 검증되지 않았다.
