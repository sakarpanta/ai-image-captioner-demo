
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

def generate_caption(image):
	inputs = processor(images=image, return_tensors="pt")
	outputs = model.generate(**inputs)
	return processor.decode(outputs[0], skip_special_tokens=True)

def caption_image(image):
	try:
		return generate_caption(image)
	except Exception as e:
		return f"An error occurred: {str(e)}"
