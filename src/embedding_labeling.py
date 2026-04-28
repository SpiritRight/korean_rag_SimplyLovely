import re
import json
import chunking
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers.document_compressors import CrossEncoderReranker

def setup_retriever(file_path: str):
    """
    지정된 파일 경로에서 문법 규칙을 로드하고 FAISS 벡터스토어를 설정합니다.
    """
    raw_text = chunking.extract_text_from_pdf(file_path)
    print(raw_text)
    
    chunks = chunking.get_chunk_list(raw_text)

    model_name = "dragonkue/snowflake-arctic-embed-l-v2.0-ko" 
    model_kwargs = {'device': 'cuda'} 
    encode_kwargs = {'normalize_embeddings': True}

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    
    vectorstore = FAISS.from_texts(texts=chunks, embedding=embeddings)
    return vectorstore


def main():
 
    corpus_file_path = "resource/국어 지식 기반 생성(RAG) 참조 문서.pdf"
    vectorstore = setup_retriever(corpus_file_path)

    if vectorstore is None:
        return # 파일이 없으면 함수 종료
    
    input_file_path = "resource/korean_language_rag_V1.0_train_dev_merged.json"
    try:
        with open(input_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"오류: '{input_file_path}' 파일을 찾을 수 없습니다. 원본 JSON 파일명을 확인해주세요.")
        return

    augmented_data = []
  
    for entry in data:
        answer_text = entry["output"]["answer"]

        # '가 옳다.' 또는 '이 옳다.' 패턴을 찾고 그 뒤의 설명 부분 추출
        match = re.search(r'(?:가|이)\s*옳다\.\s*(.*)', answer_text, re.DOTALL)

        # re-ranker 사용 X
        if match:
            explanation_query = match.group(1).strip()
            results = vectorstore.similarity_search(explanation_query, k=1)
            # print("results:")
            # print(results)
            positive_chunks = [res.page_content for res in results]
            entry['positive_chunk'] = positive_chunks[0]
        else:
           
            entry['positive_chunk'] = None
            print(f"Warning: ID {entry['id']}의 answer에서 '가/이 옳다.' 패턴을 찾지 못했습니다.")
            
        augmented_data.append(entry)

    output_file_path = "resource/snowflake-train_dev_with_chunk_label.json"
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump(augmented_data, f, ensure_ascii=False, indent=4)

    print(f"positive chunk labeling 완료. '{output_file_path}'")

if __name__ == "__main__":
    main()