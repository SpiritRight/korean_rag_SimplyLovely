import json

# 입력 파일 경로
train_file = 'korean_language_rag_V1.0_train.json'
dev_file = 'korean_language_rag_V1.0_dev.json'

# 출력 파일 경로
output_file = 'korean_language_rag_V1.0_train_dev_merged.json'

# 첫 번째 파일(train) 읽기
try:
    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
except FileNotFoundError:
    print(f"오류: '{train_file}' 파일을 찾을 수 없습니다.")
    train_data = []

# 두 번째 파일(dev) 읽기
try:
    with open(dev_file, 'r', encoding='utf-8') as f:
        dev_data = json.load(f)
except FileNotFoundError:
    print(f"오류: '{dev_file}' 파일을 찾을 수 없습니다.")
    dev_data = []

# 두 데이터 리스트를 하나로 합치기
merged_data = train_data + dev_data

# 합친 데이터를 새로운 JSON 파일로 저장
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(merged_data, f, ensure_ascii=False, indent=4)

print(f"파일 병합 완료! 총 {len(merged_data)}개의 데이터가 '{output_file}' 파일에 저장되었습니다.")