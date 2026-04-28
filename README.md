# Korean Grammar RAG Data Preprocessing

2025 국립국어원 AI말평 한국어 어문 규범 RAG 과제에서 사용한 데이터 전처리 코드입니다.

이 저장소는 LLM 학습, LoRA/DoRA fine-tuning, 최종 추론 코드를 포함하지 않습니다. 제가 담당한 RAG 데이터 파트인 PDF 구조 기반 chunking, 참조문서 QA 포맷 변환, 정답 설명 기반 weak positive chunk labeling 코드만 정리했습니다.

대회 원본 train/dev/test 데이터와 참조 PDF는 공개 범위 문제로 포함하지 않습니다.

## Scope

담당 범위:

- 어문 규범 PDF 구조 분석
- `<규정명>` 기준 1차 분리
- `[붙임]`, `(1)`, `￭`, 예시 항목 등 문서 구조를 고려한 2차 chunking
- 하위 chunk 앞에 상위 규정명을 붙여 검색 문맥 보강
- 대회 제공 참조문서를 `어문규범` QA 포맷으로 변환
- train/dev 정답 설명을 활용한 question-positive_chunk weak labeling

비담당 범위:

- LLM fine-tuning
- DoRA/LoRA 학습 파이프라인
- 최종 inference 코드
- embedding model training implementation
- 최종 모델 weight 또는 adapter checkpoint

## Files

```text
src/chunking.py
```

`PyPDF2`, `regex`, `LangChain RecursiveCharacterTextSplitter`를 사용해 어문 규범 PDF를 구조 기반으로 chunking합니다. 규정명, 하위 조항, 예시 항목이 최대한 의미 단위로 보존되도록 분리하고, 각 chunk 앞에 상위 규정명을 추가합니다.

```text
src/augment_ref_to_qa.py
```

대회 제공 참조문서를 외부 지식 추가 없이 QA 포맷으로 변환합니다. `<규정명>`을 question으로, 해당 규정 내용을 answer로 구성해 `어문규범` 유형 샘플을 생성합니다.

```text
src/embedding_labeling.py
```

원본 train/dev 데이터에는 질문별 근거 passage label이 없었기 때문에, 정답 설명을 query로 사용해 가장 유사한 규범 chunk를 찾고 `positive_chunk`로 저장합니다. 검색에는 `snowflake-arctic-embed-l-v2.0-ko` embedding과 `FAISS`를 사용했습니다.

```text
src/merge_train_dev.py
```

train/dev 데이터를 병합해 후속 QA 변환 또는 weak labeling 입력으로 사용하기 위한 보조 스크립트입니다.

## Why These Tools

- `PyPDF2`: 대회 제공 PDF에서 텍스트를 로컬에서 재현 가능하게 추출하기 위해 사용했습니다.
- `regex`: `<규정명>`, `[붙임]`, `(1)`, `"가/이 옳다."`처럼 반복되는 문서 구조와 정답 설명 패턴을 안정적으로 파싱하기 위해 사용했습니다.
- `LangChain RecursiveCharacterTextSplitter`: 고정 길이 분할이 아니라 규정 문서의 구조적 경계를 우선하는 chunking을 하기 위해 사용했습니다. 전체 RAG orchestration 프레임워크로 사용한 것은 아닙니다.
- `snowflake-arctic-embed-l-v2.0-ko`: 질문 표현과 규정 표현이 표면적으로 다를 수 있어 한국어 의미 기반 검색용 embedding model로 사용했습니다.
- `FAISS`: chunk embedding을 로컬에서 빠르게 유사도 검색하기 위해 사용했습니다.

## Data Policy

이 저장소에는 다음 파일을 포함하지 않습니다.

- 대회 원본 train/dev/test JSON
- 대회 제공 reference PDF
- 최종 제출 결과 JSON
- 모델 checkpoint, LoRA/DoRA adapter
- Hugging Face token, 실행 로그, 개인 메모

`examples/`에는 실제 대회 데이터가 아닌 더미 스키마만 포함합니다.
