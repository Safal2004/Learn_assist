import os
import subprocess

files= os.listdir("video")

video_number = 1
for file in files:
    file_name= file.split("_")[0].split(".")[0]
    print(video_number, file_name)
    video_number += 1
    subprocess.run(["ffmpeg", "-i", f"video/{file}", f"audios/{video_number}_{file_name}.mp3"])