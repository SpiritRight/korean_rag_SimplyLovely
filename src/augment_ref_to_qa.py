import json
import re
import PyPDF2

def extract_text_from_pdf(pdf_path):
    """
    PyPDF2를 사용하여 PDF 파일의 텍스트를 추출합니다.
    사용자께서 제공해주신 함수를 기반으로 합니다.
    """
    try:
        with open(pdf_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n" # 페이지 구분을 위해 줄바꿈 추가
            return text
    except FileNotFoundError:
        return "오류: 파일을 찾을 수 없습니다."
    except Exception as e:
        return f"오류 발생: {e}"

def create_qa_dataset_from_text(text_content):
    """
    텍스트 내용을 파싱하여 Q&A 데이터셋을 생성합니다.
    """
    new_data = []
    # 정규 표현식을 사용하여 <> 안의 내용(질문) 추출
    rule_pattern = re.compile(r'<(.*?)>')
    
    # 텍스트를 <...> 기준으로 분리
    # 첫 번째 요소는 보통 비어있으므로 제외
    parts = rule_pattern.split(text_content)[1:]

    if not parts:
        print("텍스트에서 유효한 Q&A 패턴을 찾지 못했습니다.")
        return []

    # parts는 [질문1, 답변1, 질문2, 답변2, ...] 형태의 리스트가 됨
    for i in range(0, len(parts), 2):
        question = parts[i].strip()
        # 다음 질문이 나오기 전까지의 모든 내용을 답변으로 처리
        answer = parts[i+1].strip()

        if question and answer:
            new_data.append({"question": question, "answer": answer})
            
    return new_data

def merge_and_save_data(new_qa_data, existing_json_path, output_json_path):
    """
    기존 JSON 데이터와 새로운 Q&A 데이터를 병합하고 저장합니다.
    """
    existing_data = []
    # 1. 기존 JSON 데이터 읽기 (파일이 없으면 빈 리스트로 시작)
    try:
        with open(existing_json_path, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        print(f"'{existing_json_path}' 파일을 찾을 수 없거나 비어있어, 새로운 데이터로만 파일을 생성합니다.")
        existing_data = []

    # 다음 ID 결정을 위해 기존 데이터의 마지막 ID 확인
    last_id = 0
    if existing_data:
        # id가 문자열일 수 있으므로 int로 변환하여 비교
        last_id = max([int(item.get('id', 0)) for item in existing_data])

    # 2. 새로운 데이터를 지정된 JSON 형식으로 변환
    formatted_new_data = []
    current_id = last_id + 1
    for qa_pair in new_qa_data:
        new_entry = {
            "id": str(current_id),
            "input": {
                "question_type": "어문규범",
                "question": qa_pair["question"]
            },
            "output": {
                "answer": qa_pair["answer"]
            }
        }
        formatted_new_data.append(new_entry)
        current_id += 1
        
    # 3. 기존 데이터와 새로운 데이터 합치기
    augmented_data = existing_data + formatted_new_data

    # 4. 증강된 데이터를 새로운 JSON 파일로 저장
    try:
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(augmented_data, f, ensure_ascii=False, indent=4)
        
        print("\n--- 작업 완료 ---")
        print(f"데이터 증강이 완료되었습니다. 총 {len(formatted_new_data)}개의 새로운 데이터가 추가되었습니다.")
        print(f"전체 데이터 개수: {len(augmented_data)}개")
        print(f"결과는 '{output_json_path}' 파일에 저장되었습니다.")

    except Exception as e:
        print(f"파일 저장 중 오류 발생: {e}")


if __name__ == "__main__":
    pdf_path = '국어 지식 기반 생성(RAG) 참조 문서.pdf'
    existing_json_path = 'korean_language_rag_V1.0_train_dev_merged.json'
    output_json_path = 'korean_augmented_korean_language_rag_V1.0_train_dev_merged.json'

    extracted_text = extract_text_from_pdf(pdf_path)

    if "오류" in extracted_text:
        print(extracted_text)
    else:
        print("텍스트 추출 완료.")
        
        new_qa_list = create_qa_dataset_from_text(extracted_text)
        print(f"새로운 Q&A 데이터 {len(new_qa_list)}개 생성 완료.")

        if new_qa_list:
            # 생성된 데이터 확인 (처음 2개만 출력)
            print("\n--- 생성된 Q&A 샘플 ---")
            for item in new_qa_list[:2]:
                print(f"Q: {item['question']}")
                print(f"A: {item['answer'][:100]}...") # 답변이 길 수 있으므로 일부만 출력
                print("-" * 20)
                
            # 데이터 병합 및 파일 저장
            merge_and_save_data(new_qa_list, existing_json_path, output_json_path)

