import torch
from transformers import AutoImageProcessor, UperNetForSemanticSegmentation

class Segmentator:
    def __init__(self, model_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.processor = AutoImageProcessor.from_pretrained(
            model_path,
            use_fast=True,
            local_files_only=True
        )

        self.model = UperNetForSemanticSegmentation.from_pretrained(
            model_path,
            local_files_only=True
        )

        self.model.to(self.device)
        self.model.eval()

    def segment(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        seg = self.processor.post_process_semantic_segmentation(
            outputs,
            target_sizes=[image.size[::-1]]
        )[0]

        return seg.cpu().numpy()
