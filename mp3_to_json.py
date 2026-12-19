import whisper
import os
import subprocess
import json

model=whisper.load_model("large-v2", device="cuda")

audios=os.listdir("audios")

for audio in audios:
    if('_' in audio):
        title= audio.split("_")[1].split(".")[0]
        number= audio.split("_")[0]

        print(f"Processing audio with title {title} and number {number}")

        result=model.transcribe(f"audios/{audio}",
                                language="hi",
                                task="translate",
                                word_timestamps=False)
        
        
        
        chunks=[]
        for segment in result["segments"]:
            chunks.append({
                "number": number,
                "title": title,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"]
            })

        chunks_with_metadata= {"chunks": chunks,"text": result["text"]}

        with open(f"jsons/{audio}.json", "w") as f:
            json.dump(chunks_with_metadata, f)
        

