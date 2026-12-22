from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
load_dotenv()


def main():
    print("Hello from langchain-udemy!")
    information = """Ruturaj Dashrat Gaikwad (born 31 January 1997) is an Indian cricketer who plays for the India national cricket team. He is a right-handed top order batter. He captained the Indian team that won the gold medal in the 2022 Asian Games.

Ruturaj made his T20 International debut for the Indian team against Sri Lanka in July 2021. He played his first One Day International in October 2022 against South Africa. In domestic cricket, he plays for Maharashtra and captains the side in the T20 and List A formats. He holds the records for the most number of centuries in the Vijay Hazare Trophy and the fastest century for Maharashtra in List A cricket. He has also represented the West Zone and captained the Rest of India side in the past.

In franchise cricket, Ruturaj plays for and captains the Chennai Super Kings in the Indian Premier League (IPL). He has won the IPL title in 2021 and 2023 with the Super Kings. He was the leading run-scorer in the 2021 IPL season and won emerging player of the season award."""

    summary_template = """Given the information {information} about a person I want you to create : 1.A short summary of the person in 50 words or less. 2. A list of 5 interesting facts about the person. 3. A list of 5 questions that can be asked about the person. Please provide the output in a JSON format with keys as summary, facts and questions."""
    summary_prompt_template = PromptTemplate(
        input_variables=["information"],template=summary_template
    )
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    # llm = ChatOllama(model="gemma3:270m")
    chain = summary_prompt_template | llm
    response = chain.invoke({"information": information})
    print(response.content)

if __name__ == "__main__":
    main()
