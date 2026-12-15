import json
import urllib.request

from embedding_test import documents, build_index, top_k_search

def build_context(results):
    lines = []
    for score, doc in results:
        lines.append(str(round(score, 3)) + " - " + doc) # "- " + 문장
    return  "\n".join(lines)


def generate_answer(query, context):
    messages = [
        {"role": "system", 
         "content": (
             "너는 사용자를 돕는 비서야. 아래 자료는 사용자에 대해 알고 있는 정보야.\n"
             "자료가 도움이 되면 활용해서 자연스럽게 대답해.\n"
             "사용자에 대한 사실을 묻는데 자료에 없으면 지어내지 말고 모른다고 해."
         )},
        {"role": "user", "content": "자료:\n" + context + "\n\n질문: " + query},
    ]

    # 바이트로 포장
    body = json.dumps({
        "model": "gemma4:12b",
        "messages": messages,
        "stream": False,
    }).encode()

        # 3. 요청서 만들기
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )

    # 4. 보내고 받기
    with urllib.request.urlopen(req) as res:
        data = json.load(res)

    # 5. 답만 꺼내서 돌려주기
    return data["message"]["content"]


if __name__ == "__main__":
    index = build_index(documents)

    query = "재미있는 게임 추천해줘"
    results = top_k_search(query, index)
    context = build_context(results)

    print("질문 : " + query)
    print("찾은 자료:\n" + context)
    print("답:", generate_answer(query, context))