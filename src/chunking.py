import re
import PyPDF2
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

def extract_text_from_pdf(pdf_path):
    """PyPDF2를 사용하여 PDF 파일의 텍스트를 추출합니다."""
    try:
        with open(pdf_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                # page.extract_text()가 None을 반환하는 경우를 대비
                page_text = page.extract_text()
                if page_text:
                    text += page_text
        return text
    except FileNotFoundError:
        return "오류: 파일을 찾을 수 없습니다."
    except Exception as e:
        return f"오류 발생: {e}"



def parse_korean_grammar_rules(text: str) -> list[Document]:
    """
    주어진 텍스트에서 문법 규정을 파싱하여 Document 리스트로 반환합니다.
    <규정 제목>을 메타데이터로, 내용을 page_content로 저장합니다.
    """
    # 불필요한 공백과 줄바꿈을 정규식으로 정리
    text = re.sub(r' \n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    rules_raw = text.split('<')[1:]
    documents = []
    for rule_text in rules_raw:
        parts = rule_text.split('>', 1)
        if len(parts) == 2:
            title = parts[0].strip()
            content = parts[1].strip()
            
            # 원본 제목을 메타데이터로 저장하는 Document 객체 생성
            doc = Document(
                page_content=content,
                metadata={'source': title}
            )
            documents.append(doc)
            
    return documents


def get_chunk_list(text: str):
    """
    지정된 파일 경로에서 문법 규칙을 로드하고, 세분화된 chunk로 나누어
    최종 chunk 리스트를 반환합니다.
    """

    initial_docs = parse_korean_grammar_rules(text)

    # RecursiveCharacterTextSplitter를 사용해 세부 조항으로 2차 분리
    text_splitter = RecursiveCharacterTextSplitter(
        separators=[
            "\n\n￭",       # '￭' 기호로 시작하는 요약/추가 규칙
            "\n\n[붙임",    # '[붙임]'으로 시작하는 조항
            "\n\n(",       # '(숫자)'나 '(가)'로 시작하는 세부 조항
            "\n\n-",       # 예시 항목
            "\n\n",       # 문단
            "\n",         # 줄바꿈
            " ",
            ""
            ],
        chunk_size=300,  
        chunk_overlap=50, 
        length_function=len,
        is_separator_regex=False,
    )

    split_docs = text_splitter.split_documents(initial_docs)

    # 3. 각 chunk 내용 앞에 메타데이터(원본 제목)를 추가하여 컨텍스트 보강
    final_texts_for_embedding = []
    for doc in split_docs:
        # doc.page_content가 비어있지 않은 경우에만 추가
        if doc.page_content and doc.page_content.strip():
            # [붙임 이나 ( 가 구분자 앞에서 잘렸을 경우, 다시 붙여줌
            if not doc.page_content.startswith(('[', '(', '￭', '-')):
                 # 구분자 패턴을 확인하여 보정
                if '[붙임' in doc.metadata.get('_split_separator', ''):
                    doc.page_content = '[붙임' + doc.page_content
                elif '(' in doc.metadata.get('_split_separator', ''):
                     doc.page_content = '(' + doc.page_content

            # 메타데이터의 제목과 chunk 내용을 합쳐서 최종 텍스트 생성
            # context_added_text = f"<{doc.metadata['source']}>\n{doc.page_content.strip()}"
            chunk_text = f"<{doc.metadata['source']}>\n{doc.page_content.strip()}"
            final_texts_for_embedding.append(chunk_text)

    # 50자 미만 overlap chunk 중복 제거
    final_texts_for_embedding = sorted(list(set(final_texts_for_embedding)))

    print(f"총 chunk 수: {len(final_texts_for_embedding)}")
    print("평균 chunk 길이:", sum(len(text) for text in final_texts_for_embedding) / len(final_texts_for_embedding))
    print("최대 chunk 길이:", max(len(text) for text in final_texts_for_embedding))
    

    return final_texts_for_embedding