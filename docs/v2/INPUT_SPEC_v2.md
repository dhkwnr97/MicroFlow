# MicroFlow v2 — Processed Input Specification (`INPUT_SPEC_v2.md`)

| 항목 | 값 |
|---|---|
| spec_version | `2.0.0-draft.1` (확정 전: PRD T1.1에서 협의회 검토 후 `2.0.0`) |
| 작성일 | 2026-11-29 |
| 대상 독자 | raw microbiome 자료를 MicroFlow 입력 번들(bundle)로 변환하는 **LLM 변환기(converter)** 와 검토자 |
| 위치 | repo `docs/v2/INPUT_SPEC_v2.md` |
| 짝 문서 | `docs/v2/MICROFLOW_V2_PRD.md` (§6) |

> 이 문서만 읽고도 변환을 끝낼 수 있도록 썼다. 모든 규칙에 ID가 있다(`S-…` 구조, `F-…` 필드, `V-…` 검증). 규칙끼리 충돌하면 **§2 황금 규칙(golden rules)** 이 우선한다.

---

## 1. 목적과 범위

### 1.1 목적
출처(source)마다 저장 형식이 다른 공개 microbiome 자료를, MicroFlow가 **추가 해석 없이** 읽을 수 있는 하나의 표준 번들로 바꾼다. 변환기는 **형식만 바꾸고 정보는 바꾸지 않는다**. 정규화(normalization), 필터링(filtering), 분류체계 대응(taxonomy mapping), 결측 대치(imputation)는 MicroFlow가 결정론적으로 수행한다.

### 1.2 범위
| 포함 | 제외 |
|---|---|
| 분류군 풍부도 표(shotgun 종/SGB, 16S feature/속), 표본 metadata, 선택적 대사체 표 | raw FASTQ 처리(별도 파이프라인), 통제접근(controlled access) 자료, 유료 자료 |

---

## 2. 황금 규칙 (Golden rules) — 반드시 지킨다

| ID | 규칙 |
|---|---|
| S-01 | **값을 만들지 않는다.** 반올림, 정수화(가짜 count), pseudocount 추가, rarefaction, 재정규화(renormalization) 금지. 유일한 허용 변환은 단위 환산(예: % → 비율 ÷100, mg/dL → mmol/L)이며 모두 `phenotype_dictionary.tsv`/`CONVERSION_NOTES.md`에 기록한다. |
| S-02 | **조용히 버리지 않는다.** 표본·feature·metadata 열을 삭제하지 않는다. 제외가 필요하면 `samples.tsv`의 `include=false`와 `exclude_reason`으로 표시한다. 모든 원 metadata 열은 `extra__<원래열이름>`으로 보존한다. |
| S-03 | **ID를 바꾸지 않는다.** `sample_id`, `feature_id`는 원천의 식별자를 그대로 쓴다(앞뒤 공백 제거만 허용). |
| S-04 | **표현형을 추론하지 않는다.** 원천에 없는 값(예: 서술문에서 BMI 추정, 나이 구간을 숫자로 바꾸기)을 만들지 않는다. 구간 값은 구간 그대로(`age_bin`) 둔다. |
| S-05 | **분류체계 대응은 하지 않는다.** GTDB 이름 대응(`gtdb_*` 열)은 비워 두고 `microflow map-taxonomy`가 채운다. 변환기는 원 이름, 원 계통 문자열(lineage), NCBI taxid만 기록한다. |
| S-06 | **한 번들 = 한 프로파일러 + 한 계급(rank).** 서로 다른 프로파일러/DB 버전/계급을 한 번들에 섞지 않는다. 같은 원천에 종·속 표가 모두 있으면 번들 두 개로 만든다. |
| S-07 | **공개 자료만.** EGA, dbGaP 등 통제접근 자료나 유료 자료는 변환하지 않는다. |
| S-08 | **모든 결정은 기록한다.** 판단이 들어간 매핑(라벨, 단위, 제외)은 `CONVERSION_NOTES.md`에 근거와 함께 적는다. 확신이 80% 미만이면 `[NEEDS CHECK]`를 붙인다. |
| S-09 | **raw는 읽기 전용.** `microflow_data/raw/**`를 수정하지 않는다. 출력은 `microflow_data/processed/<dataset_id>/`에만 쓴다. |

---

## 3. 번들 구조

### 3.1 디렉터리와 파일
```text
microflow_data/processed/<dataset_id>/
├── abundance.parquet          (REQUIRED)
├── features.tsv               (REQUIRED)
├── samples.tsv                (REQUIRED)
├── phenotype_dictionary.tsv   (REQUIRED)
├── manifest.json              (REQUIRED)
├── CONVERSION_NOTES.md        (REQUIRED)
├── metabolites.parquet        (OPTIONAL; 대사체가 있을 때)
├── compounds.tsv              (OPTIONAL; metabolites.parquet가 있으면 REQUIRED)
├── tree.nwk                   (OPTIONAL; 원천이 자체 계통수를 제공할 때만, 예: cMD rowTree)
└── qc_report.json             (검증기가 생성; 변환기가 쓰지 않음)
```

### 3.2 `dataset_id` 규칙 (S-10)
형식: `<source>_<subset>_<profiler>_<rank>_v<major>`, 소문자·숫자·밑줄만.
| 예 | 뜻 |
|---|---|
| `cmd3_crc_adenoma_mpa30_species_v2` | cMD 3, CRC+선종 연구들, MetaPhlAn 3, 종 수준 |
| `borenstein_yachida2019_gtdb_species_v2` | Borenstein 자원의 Yachida 2019, GTDB 계통 이름, 종 수준 |
| `borenstein_kim2020_gtdb_genus_v2` | 같은 자원의 Kim 2020, 속 수준 |
| `hmc_v111_gg2c99_feature_v2` | HMC v1.1.1, Greengenes2 closed-ref 99% feature |
| `gmrepo_v3_mgx_ncbi_species_v2` | GMrepo v3 shotgun, NCBI taxid 종 |

### 3.3 공통 형식 규칙
| ID | 규칙 |
|---|---|
| S-11 | TSV는 UTF-8, 탭 구분, 헤더 1줄, 줄바꿈 `\n`, BOM 없음. 값 안의 탭·줄바꿈은 공백으로 바꾸고 노트에 기록 |
| S-12 | 결측(missing)은 빈 칸. 원천의 결측 표기(흔한 예: `NA`, `NaN`, `None`, `unknown`, `-`, `.`)는 빈 칸으로 바꾸고 원 코드를 사전(dictionary)의 `missing_codes_mapped`에 기록. `999`, `-1` 같은 **숫자 결측 코드는 원천 문서가 결측이라고 명시한 경우에만** 빈 칸으로 바꾼다(실제 값일 수 있으므로) |
| S-13 | parquet는 pyarrow로 쓰고 열 타입을 명시(아래 표). 압축 `zstd` 권장 |
| S-14 | 불리언(boolean)은 `true`/`false` 소문자 |
| S-15 | 범주 값은 이 문서의 통제 어휘(controlled vocabulary)를 쓰고, 원 값은 `extra__` 열에 남음 |

---

## 4. `abundance.parquet`

### 4.1 열 정의
| ID | 열 | 타입(arrow) | 필수 | 규칙 |
|---|---|---|---|---|
| F-A01 | `sample_id` | string | 예 | `samples.tsv`에 존재 |
| F-A02 | `feature_id` | string | 예 | `features.tsv`에 존재 |
| F-A03 | `value` | float64 | 예 | 유한(finite), $>0$. **0은 저장하지 않음**(희소 long 형식) |

`(sample_id, feature_id)` 쌍은 유일(unique)해야 한다.

### 4.2 값의 의미 (`manifest.json`의 `value_type`)
| `value_type` | 정의 | 예 |
|---|---|---|
| `relative_abundance` | 비율(proportion), 0–1. 원천이 %면 ÷100 | MetaPhlAn `relative_abundance`, Borenstein `genera.tsv` |
| `read_count` | 실제 할당 read 수(정수값을 float64로 저장) | DADA2/GG2 feature table, HMC 속 수준 count |
| `estimated_count` | 상대풍부도×총 read 등으로 계산된 비정수 가능 값 | cMD `counts=TRUE` 출력 `[NEEDS CHECK 정확한 정의]` |

### 4.3 미분류 질량
| ID | 규칙 |
|---|---|
| S-20 | 원천이 미분류/unknown 질량을 행으로 제공하면(예: MetaPhlAn `UNKNOWN`/`UNCLASSIFIED`, GMrepo `ncbi_taxon_id=-1`) 그 값을 `feature_id = "__UNCLASSIFIED__"`로 저장 |
| S-21 | 원천이 미분류 행을 주지 않으면 만들지 않는다(S-01). `manifest.unclassified_reported=false` |
| S-22 | `relative_abundance`이고 `unclassified_reported=true`이면 표본별 합은 $[0.99, 1.01]$이어야 함(V-021) |

### 4.4 계급 순도 (rank purity)
| ID | 규칙 |
|---|---|
| S-23 | 특수 feature(`__UNCLASSIFIED__`)를 제외한 모든 feature는 `manifest.rank`와 같은 계급 |
| S-24 | MetaPhlAn처럼 모든 계급의 누적 행이 섞인 표는 **목표 계급이 말단인 행만** 남긴다. 종 수준: 마지막 성분이 `s__`로 시작하는 행(그리고 `|t__` 없음). SGB 수준: 마지막 성분이 `t__SGB…`인 행. 상위 계급 행을 남기면 질량이 중복된다 |
| S-25 | GMrepo처럼 `taxon_rank_level` 열이 있으면 목표 계급 행만 사용 |

### 4.5 한 표본에 여러 run이 있을 때 (S-26)
| `value_type` | 합치기 규칙 |
|---|---|
| `read_count`, `estimated_count` | feature별 합 |
| `relative_abundance` | run별 read 수를 알면 read 가중 평균, 모르면 단순 평균 + `CONVERSION_NOTES.md`에 기록 |
run 목록은 `samples.tsv`의 `run_ids`(쉼표 구분)에 남긴다.

### 4.6 금지 사항 요약
`int(round(rel*scale))` 같은 정수화, 검출한계 이하 값 0 처리, prevalence 필터, tree에 없는 feature 삭제, 표본별 재정규화 — 모두 금지(S-01, S-02).

---

## 5. `samples.tsv`

### 5.1 핵심 열 (core columns)
| ID | 열 | 타입 | 필수 | 규칙 |
|---|---|---|---|---|
| F-S01 | `sample_id` | string | 예 | 유일. 원천 표본 ID |
| F-S02 | `subject_id` | string | 예 | 피험자 ID. 없으면 `sample_id` 복사 + `subject_id_inferred=true` |
| F-S03 | `subject_id_inferred` | bool | 예 | |
| F-S04 | `study_id` | string | 예 | 논문/데이터셋 단위 ID (예: `ZellerG_2014`, `YACHIDA_CRC_2019`) |
| F-S05 | `project_id` | string | 권장 | 서열 저장소 프로젝트(BioProject `PRJNA…`/`PRJEB…`/`PRJDB…`, `ERP…`, `SRP…`). 모르면 빈 칸. **층화(stratification)의 기본 단위이므로 가능한 한 채운다** |
| F-S06 | `batch_id` | string | 선택 | 서열분석 배치/센터 |
| F-S07 | `run_ids` | string | 권장 | run accession 쉼표 구분 |
| F-S08 | `body_site` | enum | 예 | `stool`, `rectal_swab`, `mucosal_biopsy`, `oral`, `other` |
| F-S09 | `sequencing_type` | enum | 예 | `shotgun`, `amplicon_16s`, `amplicon_its`, `long_read_shotgun` |
| F-S10 | `amplicon_region` | string | 조건부 | 16S면 `V4`, `V3-V4`, `V1-V2` 등. shotgun이면 빈 칸 |
| F-S11 | `read_depth` | int | 권장 | 프로파일링에 쓰인 read 수(cMD `number_reads` 등) |
| F-S12 | `timepoint_days` | float | 조건부 | 종단 자료면 필수. 피험자 첫 표본 기준 일수 또는 연구 정의 일수(정의를 사전에 기록) |
| F-S13 | `visit_index` | int | 선택 | 방문 번호 |
| F-S14 | `country_iso3` | string | 권장 | ISO 3166-1 alpha-3 (예: `KOR`, `JPN`, `USA`) |
| F-S15 | `include` | bool | 예 | 기본 `true` |
| F-S16 | `exclude_reason` | string | 조건부 | `include=false`면 필수 |

### 5.2 표준 표현형 열 (있을 때만, 정의를 지켜서)
| ID | 열 | 타입 | 단위/어휘 | 원천 예 → 변환 |
|---|---|---|---|---|
| F-P01 | `condition_source` | string | 원 라벨 그대로 | cMD `study_condition`, Borenstein `Study.Group` |
| F-P02 | `case_control` | enum | `case`, `control` | 사례-대조 설계에서만. 정의(어떤 라벨이 case인지)를 사전 `transformation`에 기록 |
| F-P03 | `disease_terms` | string | MeSH 또는 MONDO ID, `|` 구분 | GMrepo `disease` (MeSH) |
| F-P04 | `age_years` | float | 년, 0–120 | 영아 개월 → `개월/12`. 구간 값은 쓰지 말 것(F-P05) |
| F-P05 | `age_bin` | string | 원 구간 문자열 | Kim 2020 `60-69` |
| F-P06 | `sex` | enum | `female`, `male` | cMD `gender` |
| F-P07 | `bmi_kg_m2` | float | kg/m² | 10–80 밖이면 값 유지 + 경고(V-033) |
| F-P08 | `crc_continuum` | ordered enum | `control` < `adenoma` < `stage_0` < `stage_I_II` < `stage_III_IV` | §5.4 매핑표 |
| F-P09 | `crc_ajcc_stage` | enum | `0`, `I`, `II`, `III`, `IV` | cMD `ajcc` |
| F-P10 | `adenoma_advanced` | enum | `yes`, `no` | 원천에 명시된 경우만 |
| F-P11 | `post_crc_surgery` | enum | `yes`, `no` | Yachida `HS` |
| F-P12 | `bristol_scale` | int | 1–7 | POYET `Usual_BristolStool_scale` |
| F-P13 | `bowel_movements_per_day` | float | 회/일 | POYET `BowelMovement_Day` (단위 확인) |
| F-P14 | `antibiotics_current` | enum | `yes`, `no` | cMD `antibiotics_current_use` |
| F-P15 | `smoking_status` | enum | `never`, `former`, `current` | 원천 범주 대응표를 사전에 기록 |
| F-P16 | `westernized` | enum | `yes`, `no` | cMD `non_westernized`의 **반대**(`non_westernized=no` → `westernized=yes`) |
| F-P17 | `fecal_calprotectin_ug_g` | float | µg/g | Franzosa `Fecal.Calprotectin` |
| F-P18 | `hba1c_percent` | float | % (NGSP) | mmol/mol이면 `% = mmol/mol / 10.929 + 2.15` |
| F-P19 | `fasting_glucose_mmol_l` | float | mmol/L | mg/dL ÷ 18.016 |
| F-P20 | `ldl_mmol_l`, `hdl_mmol_l`, `total_cholesterol_mmol_l` | float | mmol/L | mg/dL ÷ 38.67 |
| F-P21 | `triglycerides_mmol_l` | float | mmol/L | mg/dL ÷ 88.57 |
| F-P22 | `coffee_cups_per_day` | float | 잔/일 | 원천 정의 기록 |
| F-P23 | `medication_ppi`, `medication_metformin` | enum | `yes`, `no` | |
| F-P24 | `ibs_subtype` | enum | `IBS-C`, `IBS-D`, `IBS-M`, `none` | MARS `Study.Group` C/D/H |
위 목록에 없는 표현형은 `pheno__<snake_case_name>` 형식으로 새 열을 만들고 사전에 정의를 쓴다. 원 열은 항상 `extra__<원래이름>`으로도 보존(S-02).

### 5.3 반복측정(repeated measures)
| ID | 규칙 |
|---|---|
| S-30 | 모든 시점 표본을 유지. 기저(baseline) 선택은 변환기가 하지 않는다(분석 설정에서 수행) |
| S-31 | 같은 피험자는 같은 `subject_id`. 원천이 피험자를 서로 다른 형식으로 쓰면(예: 접미사) 규칙을 노트에 기록 |

### 5.4 CRC 연속체 매핑표 (F-P08)
| 원천 | 원 값 | `crc_continuum` | 비고 |
|---|---|---|---|
| Borenstein `YACHIDA_CRC_2019` | `Healthy` | `control` | |
| 〃 | `MP` (multiple polypoid adenomas) | `adenoma` | `[NEEDS CHECK]` 원 논문 정의 |
| 〃 | `Stage_0` | `stage_0` | |
| 〃 | `Stage_I_II` | `stage_I_II` | |
| 〃 | `Stage_III_IV` | `stage_III_IV` | |
| 〃 | `HS` (history of surgery) | 빈 칸 | `post_crc_surgery=yes` |
| Borenstein `KIM_ADENOMAS_2020` | `Control` / `Adenoma` / `Carcinoma` | `control` / `adenoma` / 빈 칸 | carcinoma는 병기 정보 없으면 연속체 미지정, `case_control`로만 |
| cMD | `study_condition=control` | `control` | |
| cMD | `study_condition=adenoma` | `adenoma` | |
| cMD | `study_condition=CRC` + `ajcc` 0 / I–II / III–IV | `stage_0` / `stage_I_II` / `stage_III_IV` | `ajcc` 결측이면 빈 칸 |

---

## 6. `features.tsv`

### 6.1 열 정의
| ID | 열 | 필수 | 규칙 |
|---|---|---|---|
| F-F01 | `feature_id` | 예 | 원천 행/열 이름 그대로(S-03). 유일 |
| F-F02 | `feature_namespace` | 예 | `metaphlan2_species`, `metaphlan3_species`, `metaphlan4_species`, `metaphlan4_sgb`, `gtdb_species`, `gtdb_genus`, `ncbi_taxid_species`, `ncbi_taxid_genus`, `gg2_feature`, `silva_genus`, `asv_sequence`, `special` |
| F-F03 | `namespace_version` | 예 | 예: `mpa_v30_CHOCOPhlAn_201901`, `GTDB r207`, `GG2 2022.10`, `SILVA 138.1`, 모르면 `unknown` + `[NEEDS CHECK]` |
| F-F04 | `rank` | 예 | `species`, `genus`, `sgb`, `asv`, `feature`, `special` |
| F-F05 | `taxon_name` | 조건부 | 계급 접두사(`s__`, `g__`)만 제거한 원 이름. 밑줄/공백 변환 금지(정규화는 `map-taxonomy`가 수행) |
| F-F06 | `lineage` | 권장 | 원 계통 문자열을 `;` 구분자로 통일. 계급 접두사는 `d__ p__ c__ o__ f__ g__ s__ t__`(MetaPhlAn `k__`는 `d__`로) |
| F-F07 | `lineage_system` | 권장 | `ncbi`, `gtdb`, `silva`, `gg2` |
| F-F08 | `ncbi_taxid` | 권장 | 정수. 원천이 줄 때만(MetaPhlAn `clade_taxid` 경로의 마지막 값, GMrepo `ncbi_taxon_id`) |
| F-F09 | `gtdb_release` | 도구 | 비움(`map-taxonomy`가 채움) |
| F-F10 | `gtdb_species` | 도구 | 비움 |
| F-F11 | `gtdb_node` | 도구 | 비움(LCA 배치 시 내부 노드 ID) |
| F-F12 | `map_method` | 도구 | 비움. 도구 값: `native_tree`, `sgb2gtdb_file`, `genome_vote`, `release_bridge`, `name_exact`, `lca`, `unmapped` |
| F-F13 | `map_confidence` | 도구 | 비움. 0–1 |
| F-F14 | `gtdb_candidates` | 도구 | 비움. 모호할 때 후보 목록 `|` 구분 |

### 6.2 특수 feature
| `feature_id` | `feature_namespace` | `rank` | 뜻 |
|---|---|---|---|
| `__UNCLASSIFIED__` | `special` | `special` | 원천이 보고한 미분류 질량 |

비세균 분류군(예: *Blastocystis*, 바이러스)은 일반 feature로 그대로 둔다. GTDB bac120 tree에 없으면 `map-taxonomy`가 `unmapped`로 표시하고 질량 기준 QC에 반영한다.

---

## 7. `phenotype_dictionary.tsv`, `manifest.json`, `CONVERSION_NOTES.md`

### 7.1 `phenotype_dictionary.tsv`
`samples.tsv`의 핵심 열을 제외한 **모든 열**(표준 표현형, `pheno__*`, `extra__*`)을 한 행씩 기술한다.
| 열 | 내용 |
|---|---|
| `column` | 열 이름 |
| `type` | `numeric`, `integer`, `ordinal`, `categorical`, `binary`, `text`, `datetime` |
| `unit` | 단위(없으면 빈 칸) |
| `levels` | 범주 값 목록 `|` 구분. 순서형이면 낮은→높은 순 |
| `ordered` | `true`/`false` |
| `source_columns` | 원천 열 이름 `|` 구분 |
| `transformation` | 적용한 변환(예: `value/18.016`, `C→IBS-C; D→IBS-D; H→none`) |
| `missing_codes_mapped` | 빈 칸으로 바꾼 원 결측 코드 |
| `n_nonmissing` | 비결측 수 |
| `notes` | 정의·주의·`[NEEDS CHECK]` |

### 7.2 `manifest.json` (필수 키)
```json
{
  "spec_version": "2.0.0-draft.1",
  "dataset_id": "borenstein_yachida2019_gtdb_species_v2",
  "title": "Yachida 2019 CRC stages, species profiles + fecal metabolome",
  "source": {
    "name": "Borenstein lab curated gut microbiome-metabolome collection",
    "url": "https://github.com/borenstein-lab/microbiome-metabolome-curated-data",
    "doi": ["10.1038/s41522-022-00345-5", "10.1038/s41591-019-0458-7"],
    "accessions": [],
    "license": "see source LICENSE",
    "access": "public",
    "download_date": "YYYY-MM-DD"
  },
  "raw_files": [{"path": "microbiome-metabolome-curated-data-main/data/processed_data/YACHIDA_CRC_2019/species.counts.tsv", "sha256": "<hex>", "bytes": 0}],
  "converter": {"type": "llm", "model_id": "<model>", "script_path": "scripts/converters/borenstein_v2.py", "script_sha256": "<hex>", "run_utc": "YYYY-MM-DDThh:mm:ssZ", "reviewed_by_human": false},
  "value_type": "read_count",
  "rank": "species",
  "feature_namespace": "gtdb_species",
  "namespace_version": "GTDB r20x [NEEDS CHECK]",
  "profiler": {"name": "<as stated by source>", "version": "", "database": ""},
  "unclassified_reported": false,
  "design": {"type": "case_control|cross_sectional|longitudinal|paired|cohort", "primary_phenotypes": ["crc_continuum"]},
  "counts": {"n_samples": 0, "n_features": 0, "n_subjects": 0, "n_studies": 1, "n_nonzero": 0},
  "preprocessing_applied": [],
  "tree_file": null,
  "metabolome": null,
  "known_caveats": []
}
```
| ID | 규칙 |
|---|---|
| S-40 | `preprocessing_applied`는 반드시 빈 목록(S-01). 단위 환산은 여기 쓰지 않고 사전에 쓴다 |
| S-41 | `raw_files`에는 실제로 읽은 모든 raw 파일과 SHA-256 |
| S-42 | `converter.reviewed_by_human`은 사람이 검토한 뒤에만 `true` |

### 7.3 `CONVERSION_NOTES.md` 필수 절
1. 원천 요약(무엇, 어디서, 어떤 논문)
2. raw 파일 구조 조사 결과(방향(orientation), 행·열 수, 값 범위, 표본별 합 분포, 계급)
3. 모든 매핑 결정과 근거(라벨·단위·제외)
4. `[NEEDS CHECK]` 목록
5. 검증기 경고와 수용 사유

---

## 8. 원천별 레시피 (Recipes)

### R-1 curatedMetagenomicData (cMD, R/Bioconductor)
| 단계 | 내용 |
|---|---|
| 1 | R env `Microflow_env`에서 `curatedMetagenomicData` 로드. `sampleMetadata`를 연구 목록으로 필터 |
| 2 | `returnSamples(<filtered>, "relative_abundance", rownames = "long")`로 TreeSummarizedExperiment 획득 `[NEEDS CHECK 인자 이름: 현재 Bioconductor 문서로 확인]` |
| 3 | assay(%)를 ÷100 → long(0 제외) → `abundance.parquet`, `value_type=relative_abundance` |
| 4 | `feature_id` = long 행 이름(전체 clade 문자열) 그대로; `taxon_name`=마지막 `s__` 성분에서 접두사 제거; `lineage`=`|`→`;`, `k__`→`d__`; `feature_namespace=metaphlan3_species` (cMD 3 기준 `[NEEDS CHECK 버전]`) |
| 5 | rowTree가 있으면 `ape::write.tree(rowTree(tse))`로 `tree.nwk` 저장, tip 이름과 `feature_id` 대응표를 노트에 기록 `[NEEDS CHECK]` |
| 6 | metadata 대응: `study_name→study_id`, `subject_id→subject_id`, `gender→sex`, `age→age_years`, `BMI→bmi_kg_m2`, `study_condition→condition_source`, `ajcc→crc_ajcc_stage`, `number_reads→read_depth`, `NCBI_accession→run_ids`, `country→country_iso3`(cMD는 이미 ISO3), `non_westernized→westernized`(반대), `antibiotics_current_use→antibiotics_current`; 모든 원 열 → `extra__*` |
| 7 | `project_id`: `NCBI_accession`의 run을 ENA/SRA 메타데이터로 BioProject에 대응(공개 API). 대응 실패는 빈 칸 + 노트 |
| 주의 | `counts=TRUE`를 쓰면 `value_type=estimated_count`이며 별도 번들. 선종 연구 포함 여부를 연구 목록에 명시 |

### R-2 Borenstein microbiome–metabolome 자원
| 단계 | 내용 |
|---|---|
| 1 | 각 `data/processed_data/<DATASET>/` 폴더가 하나의 원천 데이터셋. 표는 **행=표본(`Sample` 열), 열=feature** |
| 2 | 열 이름은 GTDB식 전체 계통 문자열(예: `d__Bacteria;...;g__Odoribacter;s__Odoribacter sp905193145`). `feature_id`=열 이름 그대로, `taxon_name`=마지막 성분 접두사 제거, `lineage`=열 이름, `feature_namespace=gtdb_species` 또는 `gtdb_genus`, `namespace_version`=사용 release(자원 문서·`scripts/data_organization/gtdb_utils.R`에서 확인; `references/gtdb`에 r202/r207 존재) `[NEEDS CHECK]` |
| 3 | `species.counts.tsv`/`genera.counts.tsv`가 있으면 `read_count` 번들, `species.tsv`/`genera.tsv`는 `relative_abundance` 번들(KIM `genera.tsv` 행 합 = 1 확인; 다른 데이터셋·`species.tsv`는 표본별 합을 직접 확인). 둘 다 있으면 count를 우선하고 상대풍부도 번들은 만들지 않아도 됨(노트 기록) |
| 4 | 종 표가 없는 데이터셋(예: KIM, POYET, KANG)은 속(genus) 번들만 |
| 5 | `metadata.tsv`: `Sample→sample_id`, `Subject→subject_id`, `Dataset→study_id`, `Study.Group→condition_source`(+ §5.4 매핑), `Age`(+`Age.Units`) → `age_years` 또는 `age_bin`(구간이면), `Gender→sex`, `BMI→bmi_kg_m2`, 나머지 → `extra__*` |
| 6 | `mtb.tsv`(행=표본, 열=화합물) → `metabolites.parquet`(long: `sample_id, compound_id, value`, 0도 측정값이면 저장), `mtb.map.tsv` → `compounds.tsv`(`compound_id, name, hmdb, kegg, superpathway, subpathway, high_confidence`) |
| 주의 | 대사체 값의 정규화 방식은 데이터셋마다 다름 → `manifest.metabolome.normalization`에 원 문서 표현을 그대로 기록, 변환 금지 |

### R-3 GMrepo v3 (일괄 다운로드)
| 단계 | 내용 |
|---|---|
| 1 | `sample_to_run_info.txt`에서 `experiment_type == "METAGENOMIC"`만 |
| 2 | `species_abundance.txt`에서 `taxon_rank_level == "species"`만(S-25). `relative_abundance`(%) ÷100. `ncbi_taxon_id == -1`은 `__UNCLASSIFIED__` `[NEEDS CHECK -1의 의미]` |
| 3 | `accession_id`(run) → `sample_id` 대응, 다중 run은 S-26 |
| 4 | `feature_id = "ncbi:<taxid>"`, `feature_namespace=ncbi_taxid_species`, `ncbi_taxid`=taxid |
| 5 | `project_id`(필수로 채움), `disease→disease_terms`(MeSH), `phenotype→condition_source`, `host_age→age_years`, `sex`, `BMI`, `country`(국가명 → ISO3 변환, 대응표 노트) |
| 주의 | 프로젝트별로 사례/대조 구성 요약표(프로젝트 × 라벨 표본 수)를 노트에 첨부. v2 추론은 사례와 대조가 공존하는 프로젝트만 쓴다 |

### R-4 Human Microbiome Compendium (HMC v1.1.1, 16S)
| 단계 | 내용 |
|---|---|
| 1 | feature 표: `qza/gg2-2022.10-cref99.biom.qza`(QIIME 2 artifact = zip; 내부 `<uuid>/data/feature-table.biom`)를 읽어 long `read_count` → `hmc_v111_gg2c99_feature_v2` |
| 2 | 속 표 `taxonomy/taxonomic_table.csv.gz`(행=`<project>_<run>` 표본, 열=속 계통 문자열, 값=read count)는 별도 번들 `hmc_v111_genus_v2`(`feature_namespace=silva_genus` `[NEEDS CHECK 분류 DB]`) |
| 3 | `metadata/sample_metadata.tsv`: `srs→sample_id`, `project→project_id`, `srr→run_ids`, `iso`(ISO2) → `country_iso3`, `region→extra__region` |
| 4 | `metadata/tags.tsv.gz`(long: `project, srr, srs, tag, value`)를 표본별로 펼친다. 표준 표현형 대응은 **부록 A의 정규화 사전**만 사용. 사전에 없는 tag는 `extra__tag__<소문자_snake>`로 보존 |
| 주의 | tag 값은 자유 입력이 많다(단위·범주 혼재). 숫자 변환 실패 값은 빈 칸 + 원 값은 `extra__` 열에 남음 |

### R-5 IBDMDB / HMP2 (ibdmdb.org)
| 단계 | 내용 |
|---|---|
| 1 | `mgx/merged_taxonomy/taxonomic_profiles*.tsv.gz`: 열=표본(`<id>_profile` → 접미사 `_profile` 제거 규칙을 노트에 기록), 행=MetaPhlAn clade. S-24로 `s__` 말단 행만 |
| 2 | 값은 % → ÷100. `UNKNOWN` 행이 있으면 `__UNCLASSIFIED__` |
| 3 | `metadata/hmp2_metadata_2018-08-20.csv`는 `data_type == "metagenomics"` 행만 대응 `[NEEDS CHECK 열 이름]`; `Participant ID→subject_id`, `week_num→timepoint_days = week_num*7`(정의 기록), `diagnosis→condition_source`, `site_name→extra__site_name` |
| 4 | `dysbiosis_scores.tsv`는 `pheno__hmp2_dysbiosis_score`로 결합(키 대응 규칙 기록) |
| 주의 | v1에서 CSV 내부 쉼표로 진단 열이 어긋난 사례가 있었다. 표준 CSV 파서(따옴표 처리)를 쓰고 행 수를 검산 |

### R-6 일반 MetaPhlAn 출력 (논문 보충자료 등)
MetaPhlAn 버전과 DB 이름(`#mpa_v…` 헤더)을 반드시 읽어 `namespace_version`에 기록. S-24 적용. SGB(`t__SGB…`) 행이 있으면 MetaPhlAn 4 → `metaphlan4_sgb` 번들 별도.

**MetaPhlAn 4.3 (2026-11-26 출시) 추가 규칙**
| ID | 규칙 |
|---|---|
| R-6.1 | DB 이름 예: `mpa_vJan26_CHOCOPhlAnSGB_202611`. 이 문자열 전체를 `namespace_version`에 기록한다. 4.3의 세균·고세균 marker는 vJan26와 같으므로, vJan26(4.2.x)와 vJan26_…_202611(4.3) 프로파일은 SGB ID가 같다고 보고 한 번들에 합칠 수 있다. 단, 두 버전을 섞었다면 `CONVERSION_NOTES.md`에 표본별 버전을 남긴다. vJun23 이전 DB와는 합치지 않는다(SGB 집합이 다름) |
| R-6.2 | 4.3은 진핵생물을 `t__EGB<id>` 행으로 보고한다(이전 EUK marker 대체). EGB 행은 세균 tree에 배치할 수 없으므로 `abundance.parquet`에서 **분리**하여 `eukaryotes.parquet`(같은 long 형식)에 저장하고, 세균·고세균 행의 합을 다시 정규화하지 **않는다**(원 비율 유지). 정규화 여부를 manifest의 `eukaryote_handling`에 기록 |
| R-6.3 | 4.3 헤더의 `#Average read length` 값을 `samples.tsv`의 `avg_read_length`(선택 열)로 옮긴다. `--stat_q_egb` 등 실행 인자가 헤더에 있으면 manifest의 `profiler_args`에 그대로 복사 |
| R-6.4 | long-read 프로파일(`--long_reads`, minimap2 index)은 `library_layout=long_read`로 표시하고 short-read 번들과 같은 층(stratum)에 섞지 않는다 |
| R-6.5 | GTDB 이름이 필요하면 MetaPhlAn이 제공하는 `sgb_to_gtdb_profile.py`(4.3에서 반올림 오류 수정됨)를 쓰고, 그 결과는 `feature_namespace=gtdb_species`, `namespace_version=GTDB r226`(2026-11-29 확인: MetaPhlAn 4.3 vJan26_202611의 SGB→GTDB 대응 파일은 r226; vJan25는 r220, vJun23은 r207). MicroFlow는 이 변환 없이 SGB ID를 직접 r226에 배치한다(`taxonomy/sgb2gtdb.py`). 4.3 이전 버전의 `sgb_to_gtdb_profile.py` 출력은 반올림 오류 가능성이 있으므로 원 SGB 프로파일에서 다시 변환한다 |
| R-6.6 | `UNCLASSIFIED` 행은 S-20에 따라 `__UNCLASSIFIED__`로 저장. `--skip_unclassified_estimation` 사용 여부를 manifest에 기록(미분류 질량 해석이 달라짐) |

### R-7 일반 QIIME 2 / BIOM
`.qza`는 zip. `metadata.yaml`의 `type`이 `FeatureTable[Frequency]`면 `read_count`. 계통 정보(`FeatureData[Taxonomy]`)가 있으면 `features.tsv`의 `lineage`에 반영.
v2.1부터는 R-10의 `microflow convert`가 이 경로를 대신한다.

---


### R-8 Metalog (metalog.embl.de, 2026-11-29 판)
| 규칙 | 내용 |
|---|---|
| R-8.1 | metadata는 `human_extended_wide_<date>.tsv.gz`, 프로파일은 `Taxonomic_Profiles/human_metaphlan4_<date>.tsv.gz`(MetaPhlAn 4.0 vJun23, `t__SGB` 행, 단위 %)를 쓴다 |
| R-8.2 | 선택: 분변(`fecal material [ENVO:00002003]`), 성인, 피험자당 가장 이른 표본, 질병별로 환자·대조(`CTR`) 각 ≥5인 연구 |
| R-8.3 | 중복 제거: `sequencing_db_mapping_<date>.tsv.gz`로 run accession이 겹치는 표본 제거 |
| R-8.4 | 부하: `human_mlp_<date>.tsv.gz`(예측 부하, 민감도 공변량 전용). 약물: `medication_with_parents`의 ATC 코드, `available_info`에 medication이 없으면 결측 |
| R-8.5 | 실행: `scripts/data/02_ingest_metalog.py` → `interim/metalog_<date>/`(selection, profiles, placement, qc.json) |
| R-8.6 | 라이선스 ODbL-1.0: 파생 아틀라스는 같은 라이선스로 배포 |

## 9. 검증 규칙 (`microflow validate-input`)

심각도: **E**(Error, 통과 불가) / **W**(Warning, 노트에 사유 필요).
| ID | 심각도 | 검사 |
|---|---|---|
| V-001 | E | 필수 파일 6개 존재 |
| V-002 | E | `manifest.json` 스키마 일치, `spec_version` 지원 |
| V-003 | E | `raw_files` SHA-256이 현재 raw 파일과 일치 |
| V-010 | E | 계급 순도(S-23) |
| V-011 | E | `abundance`의 `sample_id`/`feature_id`가 각 표에 존재, 고아(orphan) 없음 |
| V-012 | E | `(sample_id, feature_id)` 유일 |
| V-013 | E | `value` 유한, $>0$ |
| V-014 | E | `read_count`면 모든 값이 정수값 |
| V-015 | W | `relative_abundance`인데 최대값 > 1 (% 미환산 의심) |
| V-020 | E | `relative_abundance` 표본별 합 > 1.01 |
| V-021 | E | `unclassified_reported=true`인데 표본별 합 ∉ [0.99, 1.01] |
| V-022 | W | 표본별 합 분포가 이봉(bimodal) 또는 0.5 미만 표본 존재 |
| V-023 | W | 정수화 흔적: `relative_abundance`인데 값이 $10^{-k}$ 격자에 몰림, 또는 최소 양수값이 표본마다 같음 |
| V-030 | E | `samples.tsv` 핵심 열 존재·타입 일치, `sample_id` 유일 |
| V-031 | E | 통제 어휘 위반(enum 열) |
| V-032 | E | `include=false`인데 `exclude_reason` 없음 |
| V-033 | W | 범위 밖 값(`age_years` ∉ [0,120], `bmi_kg_m2` ∉ [10,80], `bristol_scale` ∉ 1–7) |
| V-034 | E | `phenotype_dictionary.tsv`에 비핵심 열이 모두 기술됨 |
| V-035 | W | `project_id` 결측률 > 50% |
| V-036 | W | 종단 설계인데 `timepoint_days` 결측 |
| V-040 | E | `preprocessing_applied`가 빈 목록 |
| V-041 | W | `[NEEDS CHECK]`가 노트에 남아 있음 |
| V-050 | E | `metabolites.parquet`가 있으면 `compounds.tsv` 존재, ID 일치 |

검증기는 `qc_report.json`에 검사별 결과, 표본별 합 분포 요약, 계급·namespace 요약을 쓴다.

---

## 10. 작은 예시 (worked example)

`samples.tsv` (일부 열)
```text
sample_id	subject_id	subject_id_inferred	study_id	project_id	body_site	sequencing_type	read_depth	include	exclude_reason	condition_source	crc_continuum	age_years	sex	bmi_kg_m2	extra__Stage
SAMP001	SUBJ001	false	YACHIDA_CRC_2019		stool	shotgun		true		Healthy	control	61	male	23.4	Healthy
SAMP002	SUBJ002	false	YACHIDA_CRC_2019		stool	shotgun		true		MP	adenoma	58	female	21.0	MP
SAMP003	SUBJ003	false	YACHIDA_CRC_2019		stool	shotgun		true		HS		70	male	24.8	HS
```
`features.tsv` (일부)
```text
feature_id	feature_namespace	namespace_version	rank	taxon_name	lineage	lineage_system	ncbi_taxid	gtdb_release	gtdb_species	gtdb_node	map_method	map_confidence	gtdb_candidates
d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Marinifilaceae;g__Odoribacter;s__Odoribacter sp905193145	gtdb_species	GTDB r20x [NEEDS CHECK]	species	Odoribacter sp905193145	d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Marinifilaceae;g__Odoribacter;s__Odoribacter sp905193145	gtdb							
```
`abundance.parquet` (논리적 내용)
```text
sample_id	feature_id	value
SAMP001	d__Bacteria;...;s__Odoribacter sp905193145	153
```
(값·ID는 형식 설명용 예시이며 실제 자료가 아니다.)

---

### R-10 1차 가공 표의 변환 (`microflow convert`, v2.1)

| 규칙 | 내용 |
|---|---|
| R-10.1 지원 입력 | BIOM 1.0(JSON)·2.1(HDF5, `[formats]` extra의 h5py), QIIME 2 `table.qza` + `taxonomy.qza`/`taxonomy.tsv`, ASV/OTU 표(TSV/CSV/XLSX, 방향 자동) + 분류표(QIIME 2 `Feature ID`/`Taxon`, DADA2 `Kingdom`…`Species`, 2열 표), Kraken 2 report(표본당 1파일), Bracken 출력(표본당 1파일), GTDB-Tk `*.summary.tsv` + 게놈×표본 풍부도표(CoverM) |
| R-10.2 명명 체계 판별 | `D_n__` → SILVA(≤132), `k__` → Greengenes 13_8, `d__` + `_A`형 접미사·`sp000…` → GTDB/Greengenes2, `d__` + `uncultured`/`_group`/`UCG-` → SILVA 138, 열 형식 → RDP/DADA2, Kraken 2/Bracken → NCBI. `--style`로 강제 가능 |
| R-10.3 이름 정리 | `uncultured`, `metagenome`, `unidentified`, `Incertae Sedis` 등은 그 계급을 비운다. SILVA 비공식 군(`*_group`, `UCG-*`, `[Eubacterium]…`, `Prevotella_9` 같은 번호 속)은 속을 비우고 과(family) 이상에 둔다. `Escherichia-Shigella` → *Escherichia*, `Clostridium_sensu_stricto_N` → *Clostridium*. 종명이 소명만 있으면(Greengenes, DADA2) 속명을 붙인다 |
| R-10.4 GTDB 대응 | GTDB 계열 이름은 그대로 두고 r226에 있는 가장 깊은 이름까지 남긴다. NCBI 계열 이름(SILVA, Greengenes, RDP, Kraken 2/Bracken)은 종·속 이름을 게놈 기반 NCBI → GTDB 교차표(GTDB 메타데이터 다수결)로 옮기고(속 다수결이 속 아래까지 정해지지 않으면, 즉 GTDB가 그 속을 쪼갰으면 같은 이름의 GTDB 속이 있을 때 그것을 쓴다), 교차표가 없으면 이름을 직접 대조한다(GTDB가 쪼개거나 바꾼 속에서는 근사) |
| R-10.5 출력 | GTDB 계통 문자열(`d__…;…;g__…`)을 행 이름으로 하는 넓은 표(값은 원본 그대로, 같은 계통은 합산)와, 입력 특성마다 원래 분류·변환 결과·해상 계급·방법·메모를 적은 `*_conversion_report.tsv` |
| R-10.6 그 밖의 형식 | `llm_kit/`의 4개 파일(CONTEXT, HARNESS, SKILL, LOOP)을 LLM에 주고 변환한 뒤 `microflow names check`로 모든 이름이 GTDB r226에 있는지 확인한다. 유전자·경로·대사체·단백질 표는 분석 대상이 아니다 |

## 11. LLM 변환기용 프롬프트 템플릿

v2.1부터 사용자용 LLM 변환 지침은 저장소의 `llm_kit/`에 있다(R-10.6). 아래 템플릿은 번들 제작자(개발용)를 위한 것이다.

```text
역할: 당신은 MicroFlow v2 입력 변환기입니다. docs/v2/INPUT_SPEC_v2.md(이하 SPEC)를 처음부터 끝까지 읽고 따르세요.
입력: raw 경로 <경로>, 원천 설명 <URL/DOI>, 목표 dataset_id <id>.
절차:
 1) raw 파일을 조사하여 CONVERSION_NOTES.md §2를 먼저 작성(방향, 행/열 수, 값 범위, 표본별 합, 계급, 단위).
 2) SPEC §8의 해당 레시피(R-x)를 선택하고 scripts/converters/<source>_v2.py를 작성. 라이브러리 API는 Context7로 확인.
 3) 스크립트를 실행해 번들 6개 파일 생성.
 4) `microflow validate-input <bundle>` 실행. Error가 0이 될 때까지 수정. Warning은 노트 §5에 사유 기록.
 5) 금지: 값 생성·반올림·정수화·pseudocount·필터·재정규화·ID 변경·표현형 추론·GTDB 대응(SPEC §2).
 6) 확신 80% 미만 판단에는 [NEEDS CHECK]를 붙이고 사람 검토를 요청.
출력: 생성 파일 목록, 검증 결과 요약, [NEEDS CHECK] 목록.
```

---

## 부록 A. HMC tag 정규화 사전 (초안, `[NEEDS CHECK]` 실제 값 분포 확인 후 확정)
| 표준 열 | 대응 tag(소문자 기준) | 규칙 |
|---|---|---|
| `age_years` | `host_age`, `age`, `age years`, `age_corrected` | 숫자만 채택. `host_age_units`가 month면 ÷12. `age in months`는 ÷12. `age cat`, `age_cat`는 `age_bin` |
| `sex` | `sex`, `host_sex`, `infant sex` | `female/f/woman` → `female`, `male/m/man` → `male`, 그 외 빈 칸 |
| `bmi_kg_m2` | `host_body_mass_index`, `body_mass_index` | 숫자만. `bmi_cat`은 `pheno__bmi_category` |
| `pheno__stool_consistency` | `stool_consistency` | 원 범주 그대로(Bristol로 바꾸지 않음, S-04) |
| `pheno__polyp_history` | `hx_of_polyps` | `yes/no`로만 대응, 그 외 빈 칸 |
| `pheno__adenoma_at_colonoscopy` | `adenoma_detected_during_colonocsopy` (원 철자) | `yes/no` |
| `antibiotics_current` | (해당 tag 없음) | `antibiotic_history`는 `pheno__antibiotic_history`(원 범주) |
| `medication_ppi`, `medication_metformin` | `ppi`, `metformin` | `yes/no` |
| `pheno__alcohol_frequency` | `alcohol_frequency` | 원 범주 |
| `pheno__diet_type` | `diet type`, `host_diet`, `diet` | 원 범주 |
위 tag 이름과 빈도는 2026-11-29 로컬 `tags.tsv.gz`에서 확인한 것이다(예: `host_body_mass_index` 9,647행, `body_mass_index` 8,332행, `stool_consistency` 4,093행, `hx_of_polyps` 900행).

## 부록 B. 변경 이력
| 버전 | 날짜 | 내용 |
|---|---|---|
| 2.0.0-draft.1 | 2026-11-29 | 최초 초안(PRD MF-V2-PRD와 동시 작성) |
| 2.1.0 | 2026-12-10 | R-10 추가: `microflow convert`(BIOM, QIIME 2, ASV+분류표, Kraken 2, Bracken, GTDB-Tk)와 `llm_kit/`, `microflow names` |
| 2.0.0-draft.2 | 2026-11-29 | R-6.1~R-6.6 추가: MetaPhlAn 4.3(DB `mpa_vJan26_CHOCOPhlAnSGB_202611`, `t__EGB` 진핵생물 행 분리, `#Average read length`, long-read, `sgb_to_gtdb_profile.py` 수정판, GTDB r220) |
