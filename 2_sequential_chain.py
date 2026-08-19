from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os;

load_dotenv()
os.environ['LANGCHAIN_PROJECT']='Sequential LLM APP'

prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate a 5 pointer summary from the following text:\n{text}",
    input_variables=["text"]
)

model = ChatMistralAI(
    model_name="mistral-small-latest",
    temperature=0.2
)

parser = StrOutputParser()

chain1 = prompt1 | model | parser

chain = (
    {"text": chain1}
    | prompt2
    | model
    | parser
)
config={
    'tags':['llm_app','report genration','summarization'],
    'metadata':{'model':'mistral','temp':0.5,'parser':'string'}
}

result = chain.invoke({"topic": "Unemployment in India"},config=config)

print(result)