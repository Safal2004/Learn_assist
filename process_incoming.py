import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests
from config import api_key
from google import genai


def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embedding = r.json()["embeddings"] 
    return embedding

#def inference(prompt):
#    r=requests.post("http://localhost:11434/api/generate", json={
#        "model": "llama3.2",
#        "prompt": prompt,
#        "stream": False,
#    })
#    response = r.json()
#    return response

client = genai.Client(api_key=api_key)

def inference_gemini(prompt):
    stream = client.models.generate_content_stream(
        model="gemini-3.5-flash",  
        contents=prompt
    )

    full_response = ""

    for chunk in stream:
        if chunk.text:
            print(chunk.text, end="", flush=True)
            full_response += chunk.text

    print()
    return full_response



df = joblib.load('embeddings.pkl')  # Load the dataframe from the pickle file

incoming_query=input("Ask a Question: ") 

question_embedding = create_embedding([incoming_query])[0]  # Create embedding for the incoming query

similarities = cosine_similarity([question_embedding], np.vstack(df['embedding'])).flatten()  # Compute cosine similarities
#print(similarities)
top_results=30
max_indx=similarities.argsort()[::-1][0:top_results]  # Get indices of top results
#print(max_indx)
new_df=df.loc[max_indx]  # Create a new dataframe with top results
#print(new_df[["title","number","text"]])  # Print the title, number, and text of top results

prompt = f'''I am teaching Machine Learning course. Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time:

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}
---------------------------------
"{incoming_query}"
User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course
'''

#for index, item in new_df.iterrows():
#    print(index, item['title'], item['number'], item['text'] , item['start'], item['end'])  # Print index, title, number, and text of each top result

response = inference_gemini(prompt)  # Get the response from the inference function
