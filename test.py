import pytest
from table_detection import DetecteurTable


def test_table_detection():
    detector = DetecteurTable()
    #Tester avec l'image
    results = detector.predict("invoice.png")

    assert isinstance(results, dict)
    assert len(results["boxes"]) > 0  # Vérifie qu'on a trouvé au moins un tableau


def test_invalid_file():
    detector = DetecteurTable()
    #Tester avec un fichier qui n'existe pas ou n'est pas une image
    with pytest.raises(ValueError):
        detector.predict("mauvais_fichier.png")