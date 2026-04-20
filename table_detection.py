from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
from PIL import Image


class DetecteurTable :
    def __init__(self):
        #Initialisation du modèle DETR
        self.model_id = "TahaDouaji/detr-doc-table-detection"
        self.processor = DetrImageProcessor.from_pretrained(self.model_id)
        self.model = DetrForObjectDetection.from_pretrained(self.model_id)

    def predict (self, image_path : str):
        try :
            #Chargement et conversion en RGB
            image = Image.open(image_path).convert("RGB")

            inputs = self.processor(images=image, return_tensors="pt")
            with torch.no_grad():
                outputs = self.model(**inputs)

            #Redimensioner les résultats
            target_sizes = torch.tensor([image.size[::-1]])
            results = self.processor.post_process_object_detection(
                outputs, target_sizes=target_sizes, threshold=0.9
            )[0]

            #Rendre les données utilisables
            return {
                "scores": results["scores"].tolist(),
                "boxes": results["boxes"].tolist(),
                "label": "table"
            }
        except Exception as e:
            raise ValueError(f"Erreur d'image ou Impossible de lire l'image : {str(e)}")


