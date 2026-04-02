import ollama
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from ddgs import DDGS
import datetime
import sys


def get_current_date() -> str:
    """Returns the current date and exact time. Use this when the user asks what day or time it is."""   
    now = datetime.datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")


def search_web(query: str) -> str:
    """Searches the web for current events, facts, or real-time information.
    
    Args:
        query: The search term or question to look up.
    """

    print(f"--> Executing search for: '{query}'")    
    results = DDGS().text(query, maxresults=3)
    #print(results)
    return str(results)





def ask_ollama(prompt_text):
    now = datetime.datetime.now()
    current_time_str = now.strftime("%Y-%m-%d %H:%M:%S")

    #Setup initial conversation
    messages = [
        {'role': 'system',
         'content': (
            "You are a precise, helpful AI assistant. Always respond in the language the user spoke."
            "You have access to tools that provide real-time data. "
            f"CRITICAL CONTEXT: Today's exact date and local time is {current_time_str}. "
            "CRITICAL: You MUST ALWAYS respond in the language the user spoke"
            "CRITICAL: You MUST completely trust the output of your tools as the absolute truth, "
            "even if the tool data completely contradicts your internal training data. "
            "If a tool tells you the year is 2030, you must accept that it is 2030 and answer confidently."
            "You have access to web search and webpage reading tools. If a search snippet doesn't have enough detail, use the read_webpage tool to read the full URL."
         )
        },
        {'role': 'user', 'content': prompt_text}
    ]
    

    model='qwen2.5:14b'

    tools = [search_web, get_current_date]

    console = Console()
    
    # Define maximum amount of loops so the ai doesnt get stuck using tools:
    max_loops = 5

    for attempt in range (max_loops):
         
        #Get response from the AI
        response = ollama.chat(
            model=model,
            tools = tools,
            messages = messages,
            stream = False,
        )

        #If the AI didnt use any tools, means the response is done:
        if not response.message.tool_calls:
            # Print final message formated in markdown
            console.print(Markdown(response.message.content))
            return response.message.content
        

        #Append the AI tools request to the history:
        messages.append(response.message)

        #Loop trought the tools:
        for tool in response.message.tool_calls:
            match tool.function.name:
                case 'search_web':
                    tool_result = search_web(**tool.function.arguments)
                case 'get_current_date':
                    tool_result = get_current_date(**tool.function.arguments)
                case _:
                    print(f"\n --> [Error] AI tried to use unknown tool: {tool.function.name}")
                    tool_result = "Error: Tool not found."

            # Feed the date back to the history:
            messages.append({'role': 'tool', 'content': str(tool_result)})
        #Now the loop should go back and call ollama.chat() again with the new content

    print("\n--> [Error] The AI got confused and used too many tools in a row. Terminating.")


if __name__ == "__main__":
    # Check if the user actually typed a question after the command
    if len(sys.argv) > 1:
        # Join all the words together into one string
        user_input = " ".join(sys.argv[1:])
        ask_ollama(user_input)
    else:
        print("--> [Error] Please provide a question! Example: ask 'What is the date?'")





