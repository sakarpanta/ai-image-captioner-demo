
import gradio as gr
from classifier_pytorch import predict
from classifier_blip import caption_image

def combined_outputs(image):
    blip_caption = caption_image(image)
    classifier_result = predict(image)
    return blip_caption, classifier_result


iface = gr.Interface(
    fn=combined_outputs,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Textbox(label="BLIP Caption"),
        gr.Label(num_top_classes=3, label="PyTorch Classification")
    ],
    title="Image Captioning and Classification",
    description="Upload an image to get a BLIP-generated caption and PyTorch classification results."
)

iface.launch(server_name="127.0.0.1", server_port=7860)
