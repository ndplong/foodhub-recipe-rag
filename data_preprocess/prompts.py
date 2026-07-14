from langchain_core.prompts import ChatPromptTemplate

from data_preprocess.prompt_text import SYSTEM_PROMPT, USER_PROMPT

review_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ]
)
