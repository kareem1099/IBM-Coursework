import gradio as gr

def sum(x,y):
    return x+y

demo=gr.Interface(
 fn=sum,
 inputs=[gr.Number(label="x"),gr.Number(label="y")],
 outputs=gr.Number(),

)

demo.launch(server_name="127.0.0.1",server_port=7860,share=True)
