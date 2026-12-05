import dotenv
import os
from openai import OpenAI
import tiktoken
import time # To visualize the Stream True for the chunks
dotenv.load_dotenv()


class chatBot():
    def __init__(self):
        
        self.llm = OpenAI(
            api_key= os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )

        self.total_tokens = 0
        # conversation history
        self.message_text = [{
            'role' : 'system',
            'content' : 'You are a helpful AI assistant, your name is Sai_Bot. Give useful and shorter answers. Introduce yourself in the first message.'
        }]
        self.input_tokens =  0
        self.output_tokens = 0
        self.iterations = 0

    def trim_messages(self, max_number = 4):
        if len(self.message_text) <= max_number + 1:
            return 
        system_messges = [msg for msg in self.message_text if msg['role'] == 'system']
        other_messges = [msg for msg in self.message_text if msg['role'] != 'system']
        trimmed_messages = other_messges[-max_number:]
        self.message_text = [*system_messges, *trimmed_messages]

    def summarize_messages(self):
        if self.iterations % 5 != 0:
            return 
        
        system_messges = [msg for msg in self.message_text if msg['role'] == 'system']
        other_messges = [msg for msg in self.message_text if msg['role'] != 'system']
        first_messages = other_messges[0:5]
        last_messages = other_messges[5:]
        response = self.llm.chat.completions.create(
                    model='openai/gpt-oss-20b',
                    messages = [
                        {
                            'role' : 'system',
                            'content' : 'Summarize these messages by preserving the key facts and decisions'
                        },
                        *first_messages
                    ])
        summarized_messages = {
            'role' : 'system',
            'content' : f'This is the summarized Text {response.choices[0].message.content}'
        }
        self.message_text = [*system_messges, summarized_messages, * last_messages]
        print("----------------Summarization of messages done----------------")
        

    def bot(self,message):
        self.iterations += 1
        self.message_text.append({
            'role' : 'user',
            'content' : message
        })
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages = self.message_text,
            stream = True
        )

        #response_text = response.choices[0].message.content
        response_text = ''
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush = True)
                    response_text += delta
                    time.sleep(0.05)
            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens
        print()  # Move to a new line after streaming finishes

        self.message_text.append({
            'role' : 'assistant',
            'content' : response_text
        })
        
        self.summarize_messages()
        


    def chat(self):
        encoding = tiktoken.get_encoding('cl100k_base')
        while True:
                user_input = input("Ask something (type 'q' to terminate): ")
                if user_input == 'q': break
                pre_send_tokens = len(encoding.encode(user_input))                    
                print(f"[Pre-send user prompt tokens: {pre_send_tokens}]")
                
                self.bot(user_input)

    def report(self):
        for i in self.message_text:
            print(i)
        print(f"Total Input Tokens: {self.input_tokens} | Total Output Tokens: {self.output_tokens} | Grand Total: {self.total_tokens}")
        
        print(f"Estimated Cost: ${(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000:.6f}")

def main():
    bot = chatBot()
    bot.chat()
    bot.report()

if __name__ == '__main__':
    main()