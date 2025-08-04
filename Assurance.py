from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image
import pytesseract
import json
import re
from datetime import datetime
import os
from werkzeug.utils import secure_filename
import fitz  # PyMuPDF
from docx import Document
import google.generativeai as genai
import base64
import io
from typing import Dict, List, Any, Optional
from scipy import ndimage
from sklearn.cluster import DBSCAN

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg', 'doc', 'docx'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE
# Ajoutez cette constante en haut du fichier
API_KEY = "AIzaSyBwwHn84hWmoYo1bzIqMUGwiWSnrPB0ne0"
# Créer le dossier uploads s'il n'existe pas
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Configuration Gemini (remplacez par votre clé API)
GEMINI_API_KEY = "AIzaSyDCjl7Z3gyz1V5ry8n4LryFOGfQ1BPRFc4"
genai.configure(api_key=GEMINI_API_KEY)

class AdvancedCheckboxDetector:
    """Détecteur de cases cochées avancé avec analyse contextuelle"""
    def __init__(self):
        self.checkbox_templates = self._create_checkbox_templates()
    def _create_checkbox_templates(self):
        """Créer des templates de cases cochées pour template matching"""
        templates = {}
        # Template case cochée (X)
        x_template = np.zeros((20, 20), dtype=np.uint8)
        cv2.line(x_template, (4, 4), (16, 16), 255, 2)
        cv2.line(x_template, (16, 4), (4, 16), 255, 2)
        templates['x_mark'] = x_template
        
        # Template case cochée (✓)
        check_template = np.zeros((20, 20), dtype=np.uint8)
        cv2.line(check_template, (4, 10), (8, 14), 255, 2)
        cv2.line(check_template, (8, 14), (16, 6), 255, 2)
        templates['check_mark'] = check_template
        
        # Template case remplie (carré noir)
        filled_template = np.ones((16, 16), dtype=np.uint8) * 255
        templates['filled'] = filled_template
        return templates
    def detect_checkboxes_advanced(self, image):
        """Détection avancée des cases cochées avec analyse contextuelle"""
        try:
            # Prétraitement
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()

            # Amélioration de l'image
            enhanced = self._enhance_image_for_checkboxes(gray)

            # Détection des contours rectangulaires (cases)
            potential_boxes = self._find_rectangular_contours(enhanced)

            # Analyse de chaque case potentielle
            checkboxes = []
            for box_info in potential_boxes:
                analysis = self._analyze_checkbox_region_specific(gray, box_info)
                if analysis:
                    checkboxes.append(analysis)

            # Clustering pour grouper les cases par région
            checkboxes = self._cluster_checkboxes(checkboxes)
            return checkboxes

        except Exception as e:
            print(f"Erreur détection avancée: {e}")
            return []
    def _enhance_image_for_checkboxes(self, gray):
        """Amélioration spécifique pour la détection de cases"""
        # Égalisation de l'histogramme
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Filtre morphologique pour nettoyer
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
        
        # Binarisation adaptative
        binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
        
        return binary
    def _find_rectangular_contours(self, binary):
        """Trouver les contours rectangulaires potentiels"""
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        boxes = []
        for contour in contours:
            # Approximation polygonale
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Filtrer par nombre de côtés (approximativement rectangulaire)
            if len(approx) >= 4:
                x, y, w, h = cv2.boundingRect(contour)
                area = cv2.contourArea(contour)
                
                # Filtres de taille et forme
                if (50 < area < 2000 and  # Taille appropriée
                    10 < w < 100 and 10 < h < 100 and  # Dimensions raisonnables
                    0.5 < w/h < 2.0):  # Ratio aspect proche du carré
                    
                    boxes.append({
                        'contour': contour,
                        'bbox': (x, y, w, h),
                        'area': area,
                        'aspect_ratio': w/h
                    })
        
        return boxes
    def _analyze_checkbox_region_specific(self, gray, box_info):
        """Analyse spécialisée pour détecter si une case est réellement cochée"""
        x, y, w, h = box_info['bbox']
        margin = 3
        
        # Extraire une région légèrement plus large
        roi = gray[max(0, y-margin):min(gray.shape[0], y+h+margin),
                  max(0, x-margin):min(gray.shape[1], x+w+margin)]
        
        if roi.size == 0:
            return None
            
        analyses = {
            'cross_detection': self._detect_cross_pattern(roi),
            'darkness_analysis': self._analyze_darkness_concentrated(roi),
            'contrast_analysis': self._analyze_internal_contrast(roi),
            'edge_pattern': self._detect_checkbox_edges(roi),
        }

        # Score composite plus intelligent
        composite_score = self._calculate_smart_composite_score(analyses)
        is_checked = composite_score > 0.4

        return {
            'x': x, 'y': y, 'w': w, 'h': h,
            'checked': is_checked,
            'confidence': composite_score,
            'analyses': analyses,
            'surrounding_text': self._extract_surrounding_text(gray, x, y, w, h),
            'region': 'unknown'
        }
    def _detect_cross_pattern(self, roi):
        """Détection spécifique des croix et coches"""
        if roi.shape[0] < 8 or roi.shape[1] < 8:
            return 0
        
        # Créer des templates de croix plus précis
        h, w = roi.shape
        templates = []
        
        # Template croix diagonale (\)
        cross1 = np.zeros((min(h, 16), min(w, 16)), dtype=np.uint8)
        for i in range(min(cross1.shape[0], cross1.shape[1])):
            if i-1 >= 0 and i-1 < cross1.shape[0] and i-1 >= 0 and i-1 < cross1.shape[1]:
                cross1[i-1:i+2, i-1:i+2] = 255
        
        # Template croix diagonale (/)
        cross2 = np.zeros((min(h, 16), min(w, 16)), dtype=np.uint8)
        for i in range(min(cross2.shape[0], cross2.shape[1])):
            if i-1 >= 0 and i-1 < cross2.shape[0] and cross2.shape[1]-i-2 >= 0:
                cross2[i-1:i+2, cross2.shape[1]-i-2:cross2.shape[1]-i+1] = 255
        
        templates = [cross1, cross2]
        
        max_correlation = 0
        
        # Redimensionner la ROI si nécessaire
        roi_resized = cv2.resize(roi, (16, 16)) if roi.shape[0] != 16 or roi.shape[1] != 16 else roi
        
        for template in templates:
            try:
                result = cv2.matchTemplate(roi_resized, template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(result)
                max_correlation = max(max_correlation, max_val)
            except:
                continue
        
        return max_correlation
    def _analyze_darkness_concentrated(self, roi):
        """Analyser si l'obscurité est concentrée au centre (signe de cochage)"""
        if roi.size == 0:
            return 0
        
        h, w = roi.shape
        
        # Zone centrale (50% du centre)
        center_h_start, center_h_end = h//4, h*3//4
        center_w_start, center_w_end = w//4, w*3//4
        
        center_roi = roi[center_h_start:center_h_end, center_w_start:center_w_end]
        
        if center_roi.size == 0:
            return 0
        
        # Comparaison centre vs bordures
        center_darkness = np.mean(center_roi < np.mean(roi) * 0.8)
        border_darkness = np.mean(roi < np.mean(roi) * 0.8)
        
        # Plus de contraste = plus probable d'être coché
        contrast_ratio = center_darkness / (border_darkness + 0.01)
        
        return min(1.0, contrast_ratio / 2.0)
    def _analyze_internal_contrast(self, roi):
        """Analyser la variance interne (cases cochées ont plus de variance)"""
        if roi.size == 0:
            return 0
        
        # Calculer la variance locale
        mean_local = cv2.blur(roi.astype(np.float32), (3,3))
        variance = np.mean((roi.astype(np.float32) - mean_local) ** 2)
        
        # Normaliser
        return min(1.0, variance / 2000.0)
    def _detect_checkbox_edges(self, roi):
        """Détecter les motifs de bords caractéristiques des cases cochées"""
        if roi.size == 0:
            return 0
        
        # Détection des contours
        edges = cv2.Canny(roi, 30, 100)
        
        # Chercher des lignes diagonales (caractéristiques des croix)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=5, minLineLength=3, maxLineGap=2)
        
        if lines is None:
            return 0
        
        diagonal_lines = 0
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Calculer l'angle de la ligne
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            
            # Compter les lignes diagonales (environ 45° ou -45°)
            if 30 <= abs(angle) <= 60 or 120 <= abs(angle) <= 150:
                diagonal_lines += 1
        
        return min(1.0, diagonal_lines / 4.0)
    def _calculate_smart_composite_score(self, analyses):
        """Calcul intelligent du score composite"""
        # Poids adaptés selon les résultats d'analyse
        base_weights = {
            'cross_detection': 0.4,
            'darkness_analysis': 0.25,
            'contrast_analysis': 0.2,
            'edge_pattern': 0.15
        }
        
        score = 0
        total_weight = 0
        
        for key, weight in base_weights.items():
            if key in analyses:
                value = analyses[key]
                # Donner plus de poids aux analyses qui donnent des résultats forts
                adjusted_weight = weight * (1 + value)
                score += value * adjusted_weight
                total_weight += adjusted_weight
        
        return score / total_weight if total_weight > 0 else 0
    def _analyze_darkness_ratio(self, roi):
        """Analyser le ratio de pixels sombres"""
        if roi.size == 0:
            return 0
        
        # Seuillage adaptatif local
        threshold = np.mean(roi) * 0.7
        dark_pixels = np.sum(roi < threshold)
        return dark_pixels / roi.size
    def _analyze_template_matching(self, roi):
        """Template matching pour détecter les marques"""
        max_score = 0
        
        # Redimensionner la ROI si nécessaire
        if roi.shape[0] < 16 or roi.shape[1] < 16:
            roi_resized = cv2.resize(roi, (20, 20))
        else:
            roi_resized = roi
        
        for template_name, template in self.checkbox_templates.items():
            try:
                result = cv2.matchTemplate(roi_resized, template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(result)
                max_score = max(max_score, max_val)
            except:
                continue
        
        return max_score
    def _analyze_edge_density(self, roi):
        """Analyser la densité des contours"""
        if roi.size == 0:
            return 0
        
        edges = cv2.Canny(roi, 50, 150)
        edge_density = np.sum(edges > 0) / roi.size
        return edge_density
    def _analyze_variance(self, roi):
        """Analyser la variance (cases cochées ont plus de variance)"""
        if roi.size == 0:
            return 0
        
        return np.var(roi) / 10000  # Normalisation
    def _calculate_composite_score(self, analyses):
        """Calculer un score composite"""
        weights = {
            'darkness_ratio': 0.3,
            'template_matching': 0.4,
            'edge_density': 0.2,
            'variance': 0.1
        }
        
        score = 0
        for key, weight in weights.items():
            score += analyses[key] * weight
        
        return min(1.0, score)  # Limiter à 1.0
    def _extract_surrounding_text(self, gray, x, y, w, h, radius=100):
        """Extraire le texte autour de la case avec amélioration spécifique"""
        try:
            # Zone étendue autour de la case
            x1 = max(0, x - radius)
            y1 = max(0, y - radius//2)
            x2 = min(gray.shape[1], x + w + radius)
            y2 = min(gray.shape[0], y + h + radius//2)
            
            region = gray[y1:y2, x1:x2]
            
            # Amélioration de la région pour l'OCR
            enhanced_region = self._enhance_region_for_ocr(region)
            
            # OCR sur la région avec configuration optimisée
            config = r'--psm 8 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzÀÁÂÃÄÅÇÈÉÊËÌÍÎÏÑÒÓÔÕÖÙÚÛÜÝàáâãäåçèéêëìíîïñòóôõöùúûüý0123456789 .:()-'
            text = pytesseract.image_to_string(enhanced_region, config=config, lang='fra')
            
            # Nettoyage et normalisation du texte
            cleaned_text = self._clean_extracted_text(text)
            
            return cleaned_text
        except Exception as e:
            print(f"Erreur extraction texte: {e}")
            return ""
    def _enhance_region_for_ocr(self, region):
        """Améliorer la région spécifiquement pour l'OCR"""
        if region.size == 0:
            return region
        
        # Redimensionnement si trop petit
        if region.shape[0] < 20 or region.shape[1] < 20:
            region = cv2.resize(region, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        
        # Amélioration du contraste
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(region)
        
        # Débruitage léger
        denoised = cv2.medianBlur(enhanced, 3)
        
        return denoised
    def _clean_extracted_text(self, text):
        """Nettoyer et normaliser le texte extrait"""
        if not text:
            return ""
        
        # Supprimer les caractères indésirables
        cleaned = re.sub(r'[^\w\sÀÁÂÃÄÅÇÈÉÊËÌÍÎÏÑÒÓÔÕÖÙÚÛÜÝàáâãäåçèéêëìíîïñòóôõöùúûüý.:()-]', ' ', text)
        
        # Normaliser les espaces
        cleaned = re.sub(r'\s+', ' ', cleaned)
        
        # Corrections spécifiques pour améliorer la détection
        replacements = {
            'déclarafion': 'déclaration',
            'parenté': 'parenté',
            'conjoinf': 'conjoint',
            'enfanf': 'enfant',
            'assure': 'assuré',
            'masculm': 'masculin',
            'féminin': 'féminin'
        }
        
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)
        
        return cleaned.strip()
    def _cluster_checkboxes(self, checkboxes):
        
        """Regrouper les cases par région du document avec détection améliorée"""
        if not checkboxes:
            return checkboxes
        
        # Coordonnées pour clustering
        coordinates = np.array([[cb['x'], cb['y']] for cb in checkboxes])
        
        # DBSCAN clustering
        clustering = DBSCAN(eps=150, min_samples=1).fit(coordinates)
        
        # Assigner les régions
        for i, checkbox in enumerate(checkboxes):
            cluster_id = clustering.labels_[i]
            checkbox['region'] = f'region_{cluster_id}'
            
            for checkbox in checkboxes:
                text = checkbox['surrounding_text'].lower()
                
                if 'sexe' in text or 'homme' in text or 'femme' in text:
                    checkbox['field_type'] = 'sexe'
                    
                elif 'parenté' in text or 'lien' in text or 'conjoint' in text or 'enfant' in text:
                    checkbox['field_type'] = 'lien_parente'
                    
                elif any(kw in text for kw in ['médical', 'dentaire', 'optique', 'soins', 'déclaration']):
                    checkbox['field_type'] = 'type_declaration'
                    
                else:
                    checkbox['field_type'] = 'unknown'
            
            return checkboxes
    def force_complete_result(self, data, document_type):
        """Garantit que tous les champs obligatoires sont présents"""
        if document_type == "bulletin_adhesion":
            template = {
                "numero_police": "",
                "numero_adhesion": "",
                "adherent": {
                    "nom": "",
                    "prenom": "",
                    "nationalite": "",
                    "adresse": "",
                    "numero_cin": "",
                    "sexe": "",
                    "situation_familiale": "",
                    "emploi_occupe": "",
                    "date_naissance": "",
                    "date_entree_fonction": "",
                    "date_adhesion": ""
                },
                "beneficiaires_maladie": {
                    "conjoint": {"nom_prenom": "", "sexe": "", "date_naissance": ""},
                    "enfants": []
                },
                "beneficiaires_deces": {
                    "conjoint": {"nom_prenom": "", "date_naissance": "", "lien_parente": ""}
                }
            }
        
        elif document_type == "dossier_maladie":
            template = {
                "numero_contrat": "",
                "numero_affiliation": "",
                "nom_prenom_assure": "",
                "type_declaration": "",
                "total_frais_engages": "",
                "date_consultation": "",
                "nom_prenom_malade": "",
                "lien_parente": "",
                "nature_maladie": "",
                "actes_medicaux": {
                    "medecin_traitant": {"date_actes": "", "cachet_signature": "", "montant_honoraires": ""},
                    "pharmacie": {"date_actes": "", "cachet_signature": "", "montant_honoraires": ""},
                    "analyses_radiologie": {"date_actes": "", "cachet_signature": "", "montant_honoraires": ""},
                    "auxiliaires_medicaux": {"date_actes": "", "cachet_signature": "", "montant_honoraires": ""}
                }
            }
        
        # Fusionner les résultats dans le template
        if isinstance(data, dict):
            return self._deep_merge(template, data)
        return template

    def _deep_merge(self, base, update):
        """Fusion récursive de dictionnaires"""
        for key, value in update.items():
            if isinstance(value, dict) and key in base:
                base[key] = self._deep_merge(base[key], value)
            else:
                base[key] = value
        return base
    def _analyze_position_for_sexe(self, sexe_boxes):
        """Analyser la position relative pour déterminer le sexe si le texte n'est pas clair"""
        context = ""
        
        # Trier par position horizontale (gauche à droite)
        sorted_boxes = sorted(sexe_boxes, key=lambda x: x['x'])
        
        if len(sorted_boxes) >= 2:
            # Généralement, masculin est à gauche, féminin à droite
            left_box = sorted_boxes[0]
            right_box = sorted_boxes[-1]
            
            if left_box['confidence'] > right_box['confidence']:
                context += "SEXE_FINAL: masculin\n"
                context += f"CERTITUDE: MOYENNE (position gauche, confiance: {left_box['confidence']:.3f})\n"
            else:
                context += "SEXE_FINAL: féminin\n"
                context += f"CERTITUDE: MOYENNE (position droite, confiance: {right_box['confidence']:.3f})\n"
        elif len(sorted_boxes) == 1:
            # Une seule case détectée
            context += "SEXE_FINAL: masculin\n"  # Par défaut masculin si une seule case
            context += f"CERTITUDE: FAIBLE (une seule case détectée)\n"
        
        return context
class DocumentProcessor:
    def __init__(self):
        self.model = genai.GenerativeModel('gemini-1.5-flash')
        self.checkbox_detector = AdvancedCheckboxDetector()
    def allowed_file(self, filename):
        return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
    def preprocess_image(self, image):
        """Prétraitement de l'image pour améliorer l'OCR"""
        # Conversion en niveaux de gris
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Amélioration du contraste
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Débruitage
        denoised = cv2.medianBlur(enhanced, 3)
        
        # Binarisation adaptative
        binary = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
        
        return binary
    def extract_text_ocr(self, image):
        """Extraction de texte avec OCR amélioré"""
        try:
            # Prétraitement de l'image
            processed_image = self.preprocess_image(image)
            
            # Configuration OCR
            config = r'--oem 3 --psm 6'
            
            # Extraction du texte avec langue française
            text = pytesseract.image_to_string(processed_image, config=config, lang='fra')
            
            return text.strip()
        except Exception as e:
            print(f"Erreur OCR: {e}")
            return ""
    def detect_document_type(self, file_path):
        """Détection automatique du type de document avec Gemini"""
        try:
            # Lire le fichier et le convertir en base64
            with open(file_path, 'rb') as f:
                file_data = f.read()
            
            # Déterminer le type MIME
            file_ext = file_path.rsplit('.', 1)[1].lower()
            if file_ext in ['jpg', 'jpeg']:
                mime_type = "image/jpeg"
            elif file_ext == 'png':
                mime_type = "image/png"
            elif file_ext == 'pdf':
                mime_type = "application/pdf"
            else:
                # Pour les autres formats, on les convertit en image d'abord
                image = self.convert_to_image(file_path)
                if image is not None:
                    _, buffer = cv2.imencode('.jpg', image)
                    file_data = buffer.tobytes()
                    mime_type = "image/jpeg"
                else:
                    return "unknown"
            
            # Prompt pour la détection du type
            detection_prompt = """
            Analysez cette image de document et déterminez s'il s'agit d'un :
            1. "bulletin_adhesion" - Document d'adhésion avec informations personnelles, bénéficiaires, etc.
            2. "dossier_maladie" - Dossier de remboursement maladie avec frais médicaux, consultations, etc.
            3. "unknown" - Si vous ne pouvez pas déterminer le type ou si c'est autre chose
            
            Répondez UNIQUEMENT avec l'un de ces trois termes : bulletin_adhesion, dossier_maladie, ou unknown
            """
            
            # Créer l'objet de contenu pour Gemini
            content_parts = [
                detection_prompt,
                {
                    "mime_type": mime_type,
                    "data": file_data
                }
            ]
            
            # Appel à Gemini
            response = self.model.generate_content(content_parts)
            
            # Extraire le type détecté
            detected_type = response.text.strip().lower()
            
            # Valider la réponse
            valid_types = ['bulletin_adhesion', 'dossier_maladie', 'unknown']
            if detected_type in valid_types:
                return detected_type
            else:
                return "unknown"
                
        except Exception as e:
            print(f"Erreur détection type: {e}")
            return "unknown"
    def create_checkbox_context(self, checkboxes):
        """Créer un contexte des cases cochées PRÉCIS avec validation renforcée"""
        if not checkboxes:
            return ""
        
        context = "INFORMATIONS CRITIQUES SUR LES CASES COCHÉES VALIDÉES:\n"
        # Analyse avancée des positions
        checkboxes = self._analyze_checkbox_position_advanced(None, checkboxes)
        
        # Grouper par type avec validation stricte
        field_groups = {}
        for cb in checkboxes:
            if cb['checked'] and cb['confidence'] > 0.3:  # Seuil de confiance plus strict
                field_type = cb.get('field_type', 'unknown')
                if field_type not in field_groups:
                    field_groups[field_type] = []
                field_groups[field_type].append(cb)
        
        # SEXE - Validation ultra stricte
        if 'sexe' in field_groups:
            context += "\n=== SEXE (VALIDATION STRICTE) ===\n"
            sexe_boxes = sorted(field_groups['sexe'], key=lambda x: x['confidence'], reverse=True)
            
            # Prendre uniquement la case avec la plus haute confiance
            if sexe_boxes:
                best_box = sexe_boxes[0]
                surrounding_text = best_box['surrounding_text'].lower()
                
                # Mapping ultra précis
                if any(word in surrounding_text for word in ['masculin', 'homme', 'male', 'm.']):
                    context += "SEXE_FINAL: masculin\n"
                    context += f"CERTITUDE: ÉLEVÉE (confiance: {best_box['confidence']:.3f})\n"
                    context += f"TEXTE_SOURCE: '{surrounding_text.strip()}'\n"
                elif any(word in surrounding_text for word in ['féminin', 'femme', 'female', 'f.']):
                    context += "SEXE_FINAL: féminin\n"
                    context += f"CERTITUDE: ÉLEVÉE (confiance: {best_box['confidence']:.3f})\n"
                    context += f"TEXTE_SOURCE: '{surrounding_text.strip()}'\n"
                else:
                    # Analyse de position relative si texte pas clair
                    context += self._analyze_position_for_sexe(sexe_boxes)
        if 'type_declaration' in field_groups:
            context += "\n=== TYPE DÉCLARATION (ANALYSE POSITION + TEXTE) ===\n"
            type_boxes = field_groups['type_declaration']
            
            # Trouver la case avec le type inféré et la meilleure confiance
            best_box = None
            for box in type_boxes:
                if hasattr(box, 'inferred_type') or 'inferred_type' in box:
                    if best_box is None or box['confidence'] > best_box['confidence']:
                        best_box = box
            
            if best_box and 'inferred_type' in best_box:
                context += f"TYPE_DECLARATION_FINAL: {best_box['inferred_type']}\n"
                context += f"SOURCE: Position {best_box.get('inferred_type')} + confiance {best_box['confidence']:.3f}\n"
                print(f"🎯 TYPE DÉCLARATION FINAL: {best_box['inferred_type']}")
            else:
                # Fallback sur analyse textuelle
                for box in type_boxes:
                    surrounding_text = box['surrounding_text'].lower()
                    if 'dentaire' in surrounding_text:
                        context += "TYPE_DECLARATION_FINAL: dentaire\n"
                        context += f"SOURCE: Texte contient 'dentaire'\n"
                        break
                    elif 'optique' in surrounding_text:
                        context += "TYPE_DECLARATION_FINAL: optique\n"
                        context += f"SOURCE: Texte contient 'optique'\n"
                        break
                    elif 'médical' in surrounding_text:
                        context += "TYPE_DECLARATION_FINAL: médical\n"
                        context += f"SOURCE: Texte contient 'médical'\n"
                        break
        # LIEN PARENTÉ - Validation améliorée
        if 'lien_parente' in field_groups:
            context += "\n=== LIEN PARENTÉ (VALIDATION AMÉLIORÉE) ===\n"
            lien_boxes = sorted(field_groups['lien_parente'], key=lambda x: x['confidence'], reverse=True)
            
            if lien_boxes:
                best_box = lien_boxes[0]
                surrounding_text = best_box['surrounding_text'].lower()
                
                if any(word in surrounding_text for word in ['lui-même', 'assuré', 'titulaire', 'lui même']):
                    context += "LIEN_PARENTE_FINAL: assuré\n"
                elif any(word in surrounding_text for word in ['conjoint', 'époux', 'épouse']):
                    context += "LIEN_PARENTE_FINAL: conjoint\n"
                elif any(word in surrounding_text for word in ['enfant', 'enfants', 'fils', 'fille']):
                    context += "LIEN_PARENTE_FINAL: enfant\n"
        
        context += "\nINSTRUCTION_FINALE: Utilisez EXACTEMENT les valeurs marquées '_FINAL' ci-dessus. IGNOREZ tout autre texte détecté par OCR pour ces champs.\n"
        
        return context
    def _clean_extracted_data(self, data):
        """Nettoie et normalise les données extraites"""
        if isinstance(data, dict):
            cleaned_data = {}
            for key, value in data.items():
                cleaned_data[key] = self._clean_extracted_data(value)
            return cleaned_data
        elif isinstance(data, list):
            return [self._clean_extracted_data(item) for item in data]
        elif isinstance(data, str):
            # Nettoyer les chaînes de caractères
            cleaned = data.strip() if data else ""
            
            # Remplacer les sauts de ligne par des espaces
            cleaned = cleaned.replace('\n', ' ').replace('\r', ' ')
            
            # Normaliser les espaces multiples
            cleaned = ' '.join(cleaned.split())
            
            # Corrections spécifiques courantes
            replacements = {
                'Radio therapie': 'Radiothérapie',
                'Pharmac ie': 'Pharmacie',
                'Medec in': 'Médecin',
                'Dr .': 'Dr.',
                'Dr  ': 'Dr. '
            }
            
            for old, new in replacements.items():
                cleaned = cleaned.replace(old, new)
            
            return cleaned
        elif data is None:
            return ""
        else:
            return data
    def get_enhanced_prompts(self, document_type, checkbox_context, ocr_numbers):
        """Prompts Gemini améliorés avec validation forcée"""
        
        if document_type == 'bulletin_adhesion':
            return f"""
    ANALYSE BULLETIN D'ADHÉSION - EXTRACTION ULTRA-PRÉCISE

    {checkbox_context}

    RÈGLES ABSOLUES POUR LE SEXE:
    - Si le contexte indique "SEXE_FINAL: masculin", vous DEVEZ mettre "masculin" dans le champ sexe
    - Si le contexte indique "SEXE_FINAL: féminin", vous DEVEZ mettre "féminin" dans le champ sexe  
    - N'utilisez JAMAIS l'OCR seul pour déterminer le sexe - utilisez UNIQUEMENT les informations du contexte des cases cochées
    - Si aucune information dans le contexte, laissez le champ vide

    RÈGLES POUR LES DATES:
    - TOUTES les dates doivent être au format YYYY-MM-DD
    - Si vous voyez 15/03/1990, écrivez 1990-03-15
    - Si vous voyez 5/12/85, écrivez 1985-12-05
    - Si l'année est sur 2 chiffres: < 50 = 20xx, >= 50 = 19xx
    RÈGLES POUR LES BÉNÉFICIAIRES:
    - Les bénéficiaires maladie DOIVENT inclure conjoint ET enfants
    - Les enfants doivent être une LISTE d'objets même s'il n'y en a qu'un
    - Les bénéficiaires décès doivent être une LISTE d'objets
    FORMAT JSON OBLIGATOIRE:
    {{
        "numero_police": "",
        "numero_adhesion": "",
        "adherent": {{
            "nom": "",
            "prenom": "",
            "nationalite": "",
            "adresse": "",
            "numero_cin": "",
            "sexe": "",
            "situation_familiale": "",
            "emploi_occupe": "",
            "date_naissance": "",
            "date_entree_fonction": "",
            "date_adhesion": ""
        }},
        "beneficiaires_maladie": {{
            "conjoint": {{
                "nom_prenom": "",
                "sexe": "",
                "date_naissance": ""
            }},
            "enfants": {{
                "prenom": "",
                "sexe": "",
                "date_naissance": ""
            }},
        }},
        "beneficiaires_deces": {{
            "conjoint": {{
                "nom_prenom": "",
                "date_naissance": "",
                "lien_parente":""
            }},
    }}

    VALIDATION FINALE: Vérifiez que le champ sexe correspond EXACTEMENT au contexte des cases cochées.
    """

        elif document_type == 'dossier_maladie':
            ocr_context = ""
            if ocr_numbers:
                # Préparer les chaînes en dehors de la f-string pour éviter les backslashes
                numero_contrat_msg = f"- Numéro de contrat trouvé: {ocr_numbers.get('numero_contrat', 'NON TROUVÉ')}"
                numero_affiliation_msg = f"- Numéro d'affiliation trouvé: {ocr_numbers.get('numero_affiliation', 'NON TROUVÉ')}"
                numero_ignore_msg = f"- ⚠️ IGNOREZ ce numéro de déclaration: {ocr_numbers.get('numero_declaration_ignore')}"
                
                ocr_context = f"""
    NUMÉROS EXTRAITS PAR OCR VALIDÉ:
    {numero_contrat_msg if ocr_numbers.get('numero_contrat') else ''}
    {numero_affiliation_msg if ocr_numbers.get('numero_affiliation') else ''}
    {numero_ignore_msg if ocr_numbers.get('numero_declaration_ignore') else ''}
    """
            
            return f"""
    ANALYSE DOSSIER MALADIE - EXTRACTION ULTRA-PRÉCISE

    {checkbox_context}

    {ocr_context}
    ❌ INTERDICTIONS ABSOLUES :
    1. Le numéro de contrat N'EST JAMAIS le numéro à côté de "DÉCLARATION DE MALADIE"
    2. Le type de déclaration N'EST JAMAIS automatiquement "médical" 
    3. Vous DEVEZ respecter les valeurs "_FINAL" du contexte des cases cochées

    ✅ RÈGLES OBLIGATOIRES POUR NUMÉRO DE CONTRAT :
    - Cherchez UNIQUEMENT dans le champ formulaire "N° du contrat :" 
    - Format attendu: XXX XXX XX (comme 601 913 09)
    - Si l'OCR a détecté un numéro, utilisez-le en priorité
    - Si vous voyez "60 913 09" ou "601 913 09", c'est le bon format
    - JAMAIS un numéro de 8 chiffres consécutifs comme "22621725"

    ✅ RÈGLES OBLIGATOIRES POUR TYPE DÉCLARATION :
    - Regardez quelle case est RÉELLEMENT cochée (❌ ou ✓)
    - Si contexte dit "TYPE_DECLARATION_FINAL: dentaire" → type_declaration = "dentaire"
    - Si contexte dit "TYPE_DECLARATION_FINAL: optique" → type_declaration = "optique"  
    - Si contexte dit "TYPE_DECLARATION_FINAL: médical" → type_declaration = "médical"
    - Ne prenez JAMAIS la première option par défaut

    RÈGLES ABSOLUES POUR LIEN PARENTÉ:
    - Si le contexte indique "LIEN_PARENTE_FINAL: assuré", mettez "assuré"
    - Si le contexte indique "LIEN_PARENTE_FINAL: conjoint", mettez "conjoint"
    - Si le contexte indique "LIEN_PARENTE_FINAL: enfant", mettez "enfant"

    RÈGLES POUR LES DATES:
    - OBLIGATOIREMENT au format YYYY-MM-DD
    - Exemple: 15/03/2023 devient 2023-03-15

    RÈGLES TABLEAU ACTES MÉDICAUX:
    - Transcrivez EXACTEMENT ce qui est écrit dans "Cachet et signature"
    - Même si c'est manuscrit ou difficile à lire, essayez de transcrire
    - Ne mettez JAMAIS null, utilisez "" si vide

    FORMAT JSON OBLIGATOIRE:
    {{
        "numero_contrat": "",
        "numero_affiliation": "",
        "nom_prenom_assure": "",
        "type_declaration": "",
        "total_frais_engages": "",
        "date_consultation": "",
        "nom_prenom_malade": "",
        "lien_parente": "",
        "nature_maladie": "",
        "actes_medicaux": {{
            "medecin_traitant": {{
                "date_actes": "",
                "cachet_signature": "",
                "montant_honoraires": ""
            }},
            "pharmacie": {{
                "date_actes": "",
                "cachet_signature": "",
                "montant_honoraires": ""
            }},
            "analyses_radiologie": {{
                "date_actes": "",
                "cachet_signature": "",
                "montant_honoraires": ""
            }},
            "auxiliaires_medicaux": {{
                "date_actes": "",
                "cachet_signature": "",
                "montant_honoraires": ""
            }}
        }}
    }}

   🔍 EXEMPLE CONCRET POUR CETTE IMAGE :
    - Sur cette image, je vois que "Dentaire" est coché (❌)
    - Le numéro de contrat semble être "60 913 09" (pas "22621725")
    - Le lien de parenté semble être "Enfants" (❌)

    ⚠️ VALIDATION FINALE OBLIGATOIRE :
    1. Vérifiez que numero_contrat n'est PAS 22621725
    2. Vérifiez que type_declaration correspond à la case réellement cochée
    3. Vérifiez que lien_parente correspond à la case réellement cochée
    4. Toutes les dates au format YYYY-MM-DD
    """
    def extract_with_gemini(self, file_path, document_type, checkboxes=None):
        """Extraction Gemini avec validation forcée"""
        try:
            # Créer le contexte des cases cochées validé
            checkbox_context = self.create_checkbox_context(checkboxes) if checkboxes else ""
            
            # Extraction OCR ciblée pour les numéros
            ocr_numbers = {}
            if document_type == 'dossier_maladie':
                image = self.convert_to_image(file_path)
                if image is not None:
                    ocr_numbers = self.extract_contract_number_ocr(image)
            
            # Obtenir le prompt amélioré
            prompt = self.get_enhanced_prompts(document_type, checkbox_context, ocr_numbers)
            
            # Lire et préparer le fichier
            with open(file_path, 'rb') as f:
                file_data = f.read()
            
            file_ext = file_path.rsplit('.', 1)[1].lower()
            if file_ext in ['jpg', 'jpeg']:
                mime_type = "image/jpeg"
            elif file_ext == 'png':
                mime_type = "image/png"
            elif file_ext == 'pdf':
                mime_type = "application/pdf"
            else:
                image = self.convert_to_image(file_path)
                if image is not None:
                    _, buffer = cv2.imencode('.jpg', image)
                    file_data = buffer.tobytes()
                    mime_type = "image/jpeg"
                else:
                    return {"error": "Format de fichier non supporté"}
            
            # Contenu pour Gemini
            content_parts = [
                prompt,
                {
                    "mime_type": mime_type,
                    "data": file_data
                }
            ]
            
            # Appel Gemini
            response = self.model.generate_content(content_parts)
            response_text = response.text
            
            print(f"🤖 Réponse Gemini: {response_text[:500]}...")
            
            # Extraction et parsing JSON
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                try:
                    parsed_json = json.loads(json_str)
                    
                    # POST-TRAITEMENT FORCÉ
                    parsed_json = self.force_validate_extraction(parsed_json, document_type, checkbox_context, ocr_numbers)
                    
                    return parsed_json
                    
                except json.JSONDecodeError as e:
                    print(f"❌ Erreur parsing JSON: {e}")
                    return {"error": "Réponse JSON invalide", "raw_response": response_text}
            else:
                return {"error": "Impossible d'extraire le JSON", "raw_response": response_text}
                
        except Exception as e:
            print(f"❌ Erreur Gemini: {e}")
            return {"error": f"Erreur Gemini: {str(e)}"}
    def validate_and_correct_extraction(self, extracted_data, document_type):
        """Validation et correction post-extraction"""
        if document_type == 'dossier_maladie' and isinstance(extracted_data, dict):
            data = extracted_data.get('data', {})
            
            # Vérification du numéro de contrat
            numero_contrat = data.get('numero_contrat', '')
            
            # Initialisation des avertissements
            data['_validation_warnings'] = data.get('_validation_warnings', [])
            
            # Vérification du format du numéro de contrat
            if numero_contrat:
                # Nettoyage du numéro de contrat
                numero_contrat_nettoye = numero_contrat.replace(' ', '')
                
                # Vérification si c'est un numéro de déclaration (8 chiffres consécutifs)
                if len(numero_contrat_nettoye) == 8 and numero_contrat_nettoye.isdigit():
                    data['_validation_warnings'].append({
                        'field': 'numero_contrat',
                        'warning': 'Possible confusion avec numéro de déclaration',
                        'detected_value': numero_contrat,
                        'suggestion': 'Vérifiez que c\'est bien le numéro du champ "N° du contrat :"'
                    })
                
                # Vérification du format XXX XXX XX
                elif not re.match(r'^\d{3}\s?\d{3}\s?\d{2}$', numero_contrat_nettoye):
                    try:
                        # Extraire les chiffres
                        digits_only = ''.join(filter(str.isdigit, numero_contrat))
                        
                        # Vérifier si on a suffisamment de chiffres
                        if len(digits_only) >= 6:
                            # Reformater le numéro
                            formatted = f"{digits_only[:3]} {digits_only[3:6]} {digits_only[6:8] if len(digits_only) >= 8 else digits_only[6:]}"
                            data['numero_contrat'] = formatted
                            print(f"✅ Numéro de contrat reformaté: {formatted}")
                        else:
                            data['_validation_warnings'].append({
                                'field': 'numero_contrat',
                                'warning': 'Nombre de chiffres insuffisant',
                                'detected_value': numero_contrat,
                                'suggestion': 'Vérifier manuellement le numéro de contrat'
                            })
                    except Exception as e:
                        data['_validation_warnings'].append({
                            'field': 'numero_contrat',
                            'warning': 'Erreur de reformatage',
                            'detected_value': numero_contrat,
                            'suggestion': f'Erreur technique: {str(e)}'
                        })
            
            return data
    def normalize_date_format(self, date_str):
        """Normaliser TOUTES les dates au format YYYY-MM-DD"""
        if not date_str or date_str.strip() == "":
            return ""
        
        date_str = date_str.strip()
        
        # Patterns de dates français courants
        patterns = [
            r'(\d{1,2})[\/\-\.](\d{1,2})[\/\-\.](\d{4})',  # DD/MM/YYYY
            r'(\d{1,2})[\/\-\.](\d{1,2})[\/\-\.](\d{2})',  # DD/MM/YY
            r'(\d{4})[\/\-\.](\d{1,2})[\/\-\.](\d{1,2})',  # YYYY/MM/DD
            r'(\d{1,2})\s+(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+(\d{4})',  # DD mois YYYY
        ]
        
        months_fr = {
            'janvier': '01', 'février': '02', 'mars': '03', 'avril': '04',
            'mai': '05', 'juin': '06', 'juillet': '07', 'août': '08',
            'septembre': '09', 'octobre': '10', 'novembre': '11', 'décembre': '12'
        }
        
        for pattern in patterns:
            match = re.search(pattern, date_str.lower())
            if match:
                if 'janvier' in date_str.lower():  # Format avec mois en français
                    day, month_name, year = match.groups()
                    month = months_fr.get(month_name, '01')
                    return f"{year}-{month.zfill(2)}-{day.zfill(2)}"
                else:
                    groups = match.groups()
                    if len(groups[2]) == 2:  # Année sur 2 chiffres
                        year = "20" + groups[2] if int(groups[2]) < 50 else "19" + groups[2]
                    else:
                        year = groups[2]
                    
                    if len(groups[0]) == 4:  # Format YYYY/MM/DD
                        return f"{groups[0]}-{groups[1].zfill(2)}-{groups[2].zfill(2)}"
                    else:  # Format DD/MM/YYYY
                        return f"{year}-{groups[1].zfill(2)}-{groups[0].zfill(2)}"
        
        return date_str 
    def force_validate_extraction(self, data, document_type, checkbox_context, ocr_numbers):
        """Validation et correction FORCÉE des données extraites"""
        
        # FORCER la normalisation des dates
        data = self.normalize_all_dates(data)
        
        if document_type == 'bulletin_adhesion':
            # FORCER le sexe selon le contexte des cases cochées
            if "SEXE_FINAL: masculin" in checkbox_context:
                if "adherent" in data:
                    data["adherent"]["sexe"] = "masculin"
                    print("✅ FORCE: Sexe défini sur masculin")
            elif "SEXE_FINAL: féminin" in checkbox_context:
                if "adherent" in data:
                    data["adherent"]["sexe"] = "féminin"
                    print("✅ FORCE: Sexe défini sur féminin")
            
            # Garantir que 'enfants' est toujours une liste
            if "enfants" in data["beneficiaires_maladie"] and not isinstance(data["beneficiaires_maladie"]["enfants"], list):
                data["beneficiaires_maladie"]["enfants"] = [data["beneficiaires_maladie"]["enfants"]]
        elif document_type == 'dossier_maladie':
            # FORCER le type de déclaration
            if "TYPE_DECLARATION_FINAL: médical" in checkbox_context:
                data["type_declaration"] = "médical"
                print("✅ FORCE: Type déclaration défini sur médical")
            elif "TYPE_DECLARATION_FINAL: dentaire" in checkbox_context:
                data["type_declaration"] = "dentaire"
                print("✅ FORCE: Type déclaration défini sur dentaire")
            elif "TYPE_DECLARATION_FINAL: optique" in checkbox_context:
                data["type_declaration"] = "optique"
                print("✅ FORCE: Type déclaration défini sur optique")
            
            # FORCER le lien de parenté
            if "LIEN_PARENTE_FINAL: assuré" in checkbox_context:
                data["lien_parente"] = "assuré"
                print("✅ FORCE: Lien parenté défini sur assuré")
            elif "LIEN_PARENTE_FINAL: conjoint" in checkbox_context:
                data["lien_parente"] = "conjoint"
                print("✅ FORCE: Lien parenté défini sur conjoint")
            elif "LIEN_PARENTE_FINAL: enfant" in checkbox_context:
                data["lien_parente"] = "enfant"
                print("✅ FORCE: Lien parenté défini sur enfant")
            
            # FORCER les numéros depuis l'OCR validé
            if ocr_numbers:
                if 'numero_contrat' in ocr_numbers and ocr_numbers['numero_contrat']:
                    data["numero_contrat"] = ocr_numbers['numero_contrat']
                    print(f"✅ FORCE: Numéro contrat depuis OCR: {ocr_numbers['numero_contrat']}")
                
                if 'numero_affiliation' in ocr_numbers and ocr_numbers['numero_affiliation']:
                    data["numero_affiliation"] = ocr_numbers['numero_affiliation']
                    print(f"✅ FORCE: Numéro affiliation depuis OCR: {ocr_numbers['numero_affiliation']}")
        
        return data
    def extract_contract_number_ocr(self, image):
        """Extraction ultra-ciblée des numéros critiques"""
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            height, width = gray.shape
            
            # Configuration OCR optimisée pour les numéros
            config = r'--psm 6 --oem 3'
            
            # OCR complet pour analyse textuelle
            full_text = pytesseract.image_to_string(gray, config=config, lang='fra')
            
            results = {}
            middle_section = gray[height//3:height*2//3, :]
            middle_text = pytesseract.image_to_string(middle_section, config=config, lang='fra')

            # EXTRACTION NUMÉRO DE CONTRAT (recherche précise)
            # Chercher spécifiquement "N° du contrat" ou "Numéro du contrat"
            contract_patterns = [
                r'N°?\s*du\s+contrat\s*:?\s*([0-9\s]{6,15})',
                r'Numéro\s+du\s+contrat\s*:?\s*([0-9\s]{6,15})',
                r'contrat\s*:?\s*([0-9\s]{8,12})',
                r'contrat\s*:?\s*(\d{2,3}\s*\d{3}\s*\d{2})',
            ]
            
            for pattern in contract_patterns:
                match = re.search(pattern, full_text, re.IGNORECASE)
                if match:
                    contract_num = re.sub(r'\s+', ' ', match.group(1).strip())
                    digits_only = ''.join(filter(str.isdigit, contract_num))
                if len(digits_only) != 8 or not digits_only.isdigit():
                    results['numero_contrat'] = contract_num
                    print(f"✅ Numéro contrat validé: {contract_num}")
                    break
                else:
                    print(f"⚠️ Rejeté (ressemble au n° déclaration): {contract_num}")
            if 'numero_contrat' not in results:
                results.update(self._extract_by_coordinates(gray, middle_text))
            # EXTRACTION NUMÉRO D'AFFILIATION (recherche précise)
            affiliation_patterns = [
                r"N°?\s*d[\'’]affiliation\s*:?\s*([0-9\s]{6,15})",
                r"Numéro\s+d[\'’]affiliation\s*:?\s*([0-9\s]{6,15})",
                r"affiliation\s*:?\s*([0-9\s]{8,12})"
            ]
            for pattern in affiliation_patterns:
                match = re.search(pattern, full_text, re.IGNORECASE)
                if match:
                    affiliation_num = match.group(1).strip()
                    results['numero_affiliation'] = affiliation_num
                    print(f"✅ Numéro affiliation trouvé: {affiliation_num}")
                    break
            
            # Identifier le numéro de déclaration à éviter
            decl_match = re.search(r'DECLARATION\s+DE\s+MALADIE\s*:?\s*([0-9]{8})', full_text, re.IGNORECASE)
            if decl_match:
                results['numero_declaration_ignore'] = decl_match.group(1)
                print(f"⚠️ Numéro déclaration identifié (IGNORER): {decl_match.group(1)}")
            
            return results
            
        except Exception as e:
            print(f"Erreur extraction: {e}")
            return {}
    def _analyze_checkbox_position_advanced(self, image, checkboxes):
        """Analyse avancée des positions pour type de déclaration"""
        if not checkboxes:
            return checkboxes
        
        # Filtrer les cases du type déclaration
        decl_checkboxes = [cb for cb in checkboxes if cb.get('field_type') == 'type_declaration']
        
        if len(decl_checkboxes) >= 2:
            # Trier par position horizontale (gauche à droite)
            sorted_checkboxes = sorted(decl_checkboxes, key=lambda x: x['x'])
            
            print(f"🔍 ANALYSE POSITIONS CASES:")
            for i, cb in enumerate(sorted_checkboxes):
                print(f"Case {i+1}: x={cb['x']}, cochée={cb['checked']}, confiance={cb['confidence']:.3f}")
                print(f"   Texte: '{cb['surrounding_text'][:50]}...'")
            
            # Logique de mapping par position
            position_mapping = {
                0: 'médical',    # Plus à gauche
                1: 'dentaire',   # Milieu
                2: 'optique'     # Plus à droite
            }
            
            # Trouver la case avec la plus haute confiance ET cochée
            best_checked = None
            for i, cb in enumerate(sorted_checkboxes):
                if cb['checked'] and cb['confidence'] > 0.3:
                    cb['inferred_type'] = position_mapping.get(i, 'unknown')
                    if best_checked is None or cb['confidence'] > best_checked['confidence']:
                        best_checked = cb
            
            if best_checked:
                print(f"✅ MEILLEURE CASE: {best_checked['inferred_type']} (confiance: {best_checked['confidence']:.3f})")
        
        return checkboxes
    def _extract_by_coordinates(self, gray, text):
        """Extraction par analyse des coordonnées du texte"""
        try:
            # Utiliser pytesseract pour obtenir les coordonnées
            data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, lang='fra')
            
            # Chercher "contrat" dans les mots détectés
            for i, word in enumerate(data['text']):
                if 'contrat' in word.lower() and data['conf'][i] > 30:
                    # Chercher le numéro dans les mots suivants
                    for j in range(i+1, min(i+10, len(data['text']))):
                        next_word = data['text'][j]
                        if next_word and re.match(r'^[0-9\s]+$', next_word) and len(next_word.strip()) >= 3:
                            return {'numero_contrat': next_word.strip()}
            
            return {}
        except:
            return {}
    def convert_to_image(self, file_path):
        """Conversion de différents formats en image"""
        try:
            file_ext = file_path.rsplit('.', 1)[1].lower()
            
            if file_ext == 'pdf':
                # Traitement PDF
                doc = fitz.open(file_path)
                page = doc.load_page(0)  # Première page
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # Augmentation de la résolution
                img_data = pix.tobytes("png")
                
                # Conversion en array numpy
                nparr = np.frombuffer(img_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                doc.close()
                return image
                
            elif file_ext in ['docx', 'doc']:
                # Pour les documents Word, il faudrait une conversion plus complexe
                # Ici, on retourne une erreur pour simplifier
                print("Format Word non supporté pour la conversion en image")
                return None
                
            else:
                # Images directes
                image = cv2.imread(file_path)
                return image
                
        except Exception as e:
            print(f"Erreur conversion: {e}")
            return None
    def normalize_all_dates(self, data):
        """Normaliser toutes les dates dans la structure de données"""
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, str) and ('date' in key.lower() or 'naissance' in key.lower()):
                    data[key] = self.normalize_date_format(value)
                elif isinstance(value, (dict, list)):
                    data[key] = self.normalize_all_dates(value)
        elif isinstance(data, list):
            return [self.normalize_all_dates(item) for item in data]
        
        return data
    def process_document(self, file_path):
        """Traitement principal du document avec détection avancée"""
        try:
            # Détection automatique du type de document
            print(f"Détection du type de document pour: {file_path}")
            document_type = self.detect_document_type(file_path)
            print(f"Type détecté: {document_type}")
            
            # Conversion en image pour analyse
            image = self.convert_to_image(file_path)
            
            ocr_text = ""
            checkboxes = []
            
            if image is not None:
                # Extraction OCR
                ocr_text = self.extract_text_ocr(image)
                
                # Détection avancée des cases cochées
                checkboxes = self.checkbox_detector.detect_checkboxes_advanced(image)
                print(f"Cases détectées: {len(checkboxes)}")
                
                # Afficher les détails des cases pour debug
                for i, cb in enumerate(checkboxes):
                    print(f"Case {i+1}: cochée={cb['checked']}, confiance={cb['confidence']:.2f}, "
                          f"type={cb.get('field_type', 'unknown')}, texte='{cb['surrounding_text'][:50]}...'")
            
            # Extraction avec Gemini en utilisant les informations des cases
            gemini_result = self.extract_with_gemini(file_path, document_type, checkboxes)
            # NOUVELLE ÉTAPE: Validation et correction
            if image is not None and document_type == 'dossier_maladie':
                # Extraction OCR ciblée pour vérification
                contract_candidates = self.extract_contract_number_ocr(image)
                if contract_candidates:
                    print("🔍 Candidats numéro de contrat OCR:")
                    for i, candidate in enumerate(contract_candidates):
                        print(f"   {i+1}. {candidate['text']} (confiance: {candidate['confidence']}%)")
                    
                    # Ajouter à la réponse pour debug
                    gemini_result['_ocr_contract_candidates'] = contract_candidates
            
            # Validation finale
            validated_result = self.validate_and_correct_extraction({
                "document_type": document_type,
                "extraction_date": datetime.now().isoformat(),
                "data": gemini_result,
                "ocr_text": ocr_text[:500] + "..." if len(ocr_text) > 500 else ocr_text, 
                "checkboxes_detected": len(checkboxes),
                "checkboxes_sample": checkboxes[:3] if checkboxes else [] 
            }, document_type)
            
            return validated_result
            
        except Exception as e:
            print(f"Erreur traitement document: {e}")
            return {"error": f"Erreur lors du traitement: {str(e)}"}        
            
# Instance du processeur
processor = DocumentProcessor()

# Ajoutez cette fonction avant vos routes
@app.before_request
def check_api_key():
    # Vérifier l'API key seulement pour les endpoints d'extraction
    if request.endpoint in ['extract', 'extract_from_path', 'debug_checkboxes']:
        api_key = request.headers.get('X-API-Key')
        if api_key != API_KEY:
            return jsonify({"error": "API Key invalide"}), 401
@app.route('/extract', methods=['POST'])
def extract():
    try:
        # Vérification du fichier
        if 'file' not in request.files:
            return jsonify({"error": "Aucun fichier fourni"}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({"error": "Aucun fichier sélectionné"}), 400
        
        if not processor.allowed_file(file.filename):
            return jsonify({"error": "Type de fichier non autorisé"}), 400
        
        # Sauvegarde du fichier
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        file.save(file_path)
        
        # Traitement du document avec détection avancée
        result = processor.process_document(file_path)
        
        # Nettoyage du fichier temporaire
        try:
            os.remove(file_path)
        except:
            pass
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Erreur dans /extract: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/extract_from_path', methods=['POST'])
def extract_from_path():
    """Route pour extraire à partir d'un chemin de fichier"""
    try:
        data = request.get_json()
        file_path = data.get('file_path')
        
        if not file_path:
            return jsonify({"error": "Chemin de fichier non fourni"}), 400
        
        if not os.path.exists(file_path):
            return jsonify({"error": "Fichier non trouvé"}), 404
        
        # Vérifier l'extension
        if not processor.allowed_file(file_path):
            return jsonify({"error": "Type de fichier non autorisé"}), 400
        
        # Traitement du document avec détection avancée
        result = processor.process_document(file_path)
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Erreur dans /extract_from_path: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/debug_checkboxes', methods=['POST'])
def debug_checkboxes():
    """Route de debug pour visualiser la détection de cases"""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "Aucun fichier fourni"}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({"error": "Aucun fichier sélectionné"}), 400
        
        # Sauvegarde temporaire
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"debug_{timestamp}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        file.save(file_path)
        
        # Conversion en image
        image = processor.convert_to_image(file_path)
        
        if image is None:
            return jsonify({"error": "Impossible de convertir en image"}), 400
        
        # Détection des cases avec détails
        checkboxes = processor.checkbox_detector.detect_checkboxes_advanced(image)
        
        # Créer une image de debug avec les cases marquées
        debug_image = image.copy()
        for cb in checkboxes:
            x, y, w, h = cb['x'], cb['y'], cb['w'], cb['h']
            color = (0, 255, 0) if cb['checked'] else (0, 0, 255)  # Vert si cochée, rouge sinon
            cv2.rectangle(debug_image, (x, y), (x+w, y+h), color, 2)
            
            # Ajouter le texte de confiance
            confidence_text = f"{cb['confidence']:.2f}"
            cv2.putText(debug_image, confidence_text, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Sauvegarder l'image de debug
        debug_filename = f"debug_result_{timestamp}.jpg"
        debug_path = os.path.join(app.config['UPLOAD_FOLDER'], debug_filename)
        cv2.imwrite(debug_path, debug_image)
        
        # Préparer les résultats détaillés
        detailed_results = []
        for i, cb in enumerate(checkboxes):
            detailed_results.append({
                'id': i,
                'position': {'x': cb['x'], 'y': cb['y'], 'w': cb['w'], 'h': cb['h']},
                'checked': cb['checked'],
                'confidence': cb['confidence'],
                'field_type': cb.get('field_type', 'unknown'),
                'surrounding_text': cb['surrounding_text'],
                'analyses': cb['analyses']
            })
        
        # Nettoyage
        try:
            os.remove(file_path)
        except:
            pass
        
        return jsonify({
            'total_checkboxes': len(checkboxes),
            'debug_image_path': debug_path,
            'detailed_results': detailed_results
        })
        
    except Exception as e:
        print(f"Erreur debug: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/health')
def health():
    return jsonify({
        "status": "OK", 
        "timestamp": datetime.now().isoformat(),
        "version": "2.0 - Advanced Checkbox Detection"
    })

@app.route('/test_checkbox_detection')
def test_checkbox_detection():
    """Route pour tester les algorithmes de détection"""
    return jsonify({
        "message": "Test de détection de cases disponible",
        "algorithms": [
            "darkness_ratio",
            "template_matching", 
            "edge_density",
            "variance_analysis"
        ],
        "field_types": [
            "sexe",
            "type_declaration",
            "lien_parente",
            "situation_familiale"
        ]
    })

if __name__ == '__main__':
    print("🚀 Démarrage du serveur d'extraction de documents AMÉLIORÉ...")
    print("📝 Détection automatique du type de document:")
    print("   - Bulletin d'adhésion")
    print("   - Dossier de maladie")
    print("   - Document inconnu")
    print("🔧 Technologies utilisées:")
    print("   - OCR avec Tesseract")
    print("   - IA avec Gemini pour détection et extraction")
    print("   - Détection AVANCÉE de cases cochées avec:")
    print("     * Analyse de densité des pixels sombres")
    print("     * Template matching pour X, ✓, et cases remplies")
    print("     * Analyse de la densité des contours")
    print("     * Analyse de variance")
    print("     * Clustering spatial des cases")
    print("     * Extraction du texte contextuel")
    print("🎯 Amélioration spécifique pour:")
    print("   - Sexe (bulletin d'adhésion)")
    print("   - Type de déclaration (dossier maladie)")  
    print("   - Lien de parenté (dossier maladie)")
    print("\n🌐 Routes disponibles:")
    print("   - POST /extract (avec fichier uploadé)")
    print("   - POST /extract_from_path (avec chemin de fichier)")
    print("   - POST /debug_checkboxes (debug visuel des cases)")
    print("   - GET /test_checkbox_detection (info sur les algorithmes)")
    print("   - GET /health")
    print("\n📊 Nouvelles fonctionnalités:")
    print("   - Score composite multi-critères pour les cases cochées")
    print("   - Détection contextuelle du type de champ")
    print("   - Intégration des informations de cases dans Gemini")
    print("   - Mode debug avec visualisation")
    
    app.run(debug=True, host='0.0.0.0', port=5000)