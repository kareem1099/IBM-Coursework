import requests 


def download_data():
    url="https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/hTqGqoC-LrW6S79HjuJUkg/trimmed-02.wav"

    response= requests.get(url)

    local_file_path="sample_meet.wav"

    if response.status_code== 200:
        with open (local_file_path,"wb") as file :
            file.write(response.content)
            print("file saved")
    else:
        print("failed!!!")        

def transcription(sample):
    from transformers import pipeline
    pipe=pipeline("automatic-speech-recognition",
    model="openai/whisper-tiny.en",
    chunk_length_s=30)
    model_response=pipe(sample,batch_size=8)["text"]
    return model_response
