from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

def main():

    information = """
        Jesus of Nazareth is the Son of God and the promised Messiah, who became human to save mankind. He was born in Bethlehem 
        to the Virgin Mary, having been conceived by the Holy Spirit, and grew up in the town of Nazareth under the care of his 
        adoptive father, Joseph, from whom he learned the trade of a carpenter. Around the age of thirty, after being baptized by 
        John the Baptist in the Jordan River, he began his public ministry, accompanied by twelve apostles.

        Throughout his travels across Galilee and Judea, Jesus proclaimed the Kingdom of God. Through parables and profound teachings—
        such as the Sermon on the Mount—he revealed the character of God and taught that the essence of the law lies in loving God above 
        all else and one’s neighbor as oneself, while preaching forgiveness, humility, and repentance. His divine authority was also 
        manifested through countless miracles: he healed the sick, set the oppressed free, multiplied food, calmed storms, and raised the 
        dead.

        His message, along with his denunciation of the hypocrisy of the religious elites, drew opposition from the leaders in Jerusalem. 
        Betrayed by one of his own disciples, Jesus was arrested, subjected to an unjust trial, and sentenced to crucifixion by the Roman 
        governor Pontius Pilate. On the cross, he offered his life as a voluntary sacrifice, paying the price for the sins of all humanity 
        to reconcile mankind with God.

        Three days after his burial, Jesus conquered death and rose again. He appeared alive to his disciples for forty days, instructing 
        them to carry his message to all nations, and then ascended into heaven, where he reigns at the right hand of God the Father until 
        the day he returns in glory.
        """
    
    summary_template = """
        Given the information {information} about a person I want you to create:
        1. A short summary
        2. Two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    llm = ChatOpenAI(
        model="gpt-6.1-sol",
        reasoning_effort="low"
    )

    chain = summary_template | llm
    response = chain.invoke(input={"information":information})

    print(response.content)

if __name__ == "__main__":
    main()