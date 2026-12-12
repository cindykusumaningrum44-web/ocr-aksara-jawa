"""Antarmuka transliterasi.

Jangan memakai penggantian karakter satu-per-satu: Aksara Jawa memerlukan
aturan kontekstual (pasangan, sandhangan, pangkon, aksara murda, dan lainnya).
Implementasi harus divalidasi terhadap standar transliterasi yang disepakati.
"""


class TransliteratorNotConfigured(RuntimeError):
    pass


class JavaneseTransliterator:
    def __init__(self, mapping_path=None):
        self.mapping_path = mapping_path

    def convert(self, javanese_text: str) -> str:
        if not javanese_text:
            return ""
        raise TransliteratorNotConfigured(
            "Modul transliterasi belum dikonfigurasi. Kita perlu menetapkan standar ejaan/" 
            "transliterasi dan mengimplementasikan aturan aksara Jawa sebelum menghasilkan Latin."
        )
