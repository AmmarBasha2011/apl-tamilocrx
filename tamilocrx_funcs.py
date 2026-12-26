"""مولّد تلقائياً — مكتبة tamilocrx لـ APL.

مكتبة tamilocrx للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية tamilocrx، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

TAMILOCRX_FUNCS = {
    "مكتبة_سترهوب_بيانات_وتيلس_CTC_توكينيزير": "tamilocrx.strhub.data.utils.CTCTokenizer",
    "مكتبة_سترهوب_بيانات_وتيلس_CTC_توكينيزير_ينكود": "tamilocrx.strhub.data.utils.CTCTokenizer.encode",
    "مكتبة_سترهوب_بيانات_وتيلس_أساس_توكينيزير": "tamilocrx.strhub.data.utils.BaseTokenizer",
    "مكتبة_سترهوب_بيانات_وتيلس_أساس_توكينيزير_ديكود": "tamilocrx.strhub.data.utils.BaseTokenizer.decode",
    "مكتبة_سترهوب_بيانات_وتيلس_أساس_توكينيزير_ينكود": "tamilocrx.strhub.data.utils.BaseTokenizer.encode",
    "مكتبة_سترهوب_بيانات_وتيلس_تشارسيت_ادابتير": "tamilocrx.strhub.data.utils.CharsetAdapter",
    "مكتبة_سترهوب_بيانات_وتيلس_توكينيزير": "tamilocrx.strhub.data.utils.Tokenizer",
    "مكتبة_سترهوب_بيانات_وتيلس_توكينيزير_ينكود": "tamilocrx.strhub.data.utils.Tokenizer.encode",
    "مكتبة_سترهوب_موديلس_أساس_CTC_سيستيم": "tamilocrx.strhub.models.base.CTCSystem",
    "مكتبة_سترهوب_موديلس_أساس_CTC_سيستيم_فوروارد_لوجيتس_لوس": "tamilocrx.strhub.models.base.CTCSystem.forward_logits_loss",
    "مكتبة_سترهوب_موديلس_أساس_أساس_سيستيم": "tamilocrx.strhub.models.base.BaseSystem",
    "مكتبة_سترهوب_موديلس_أساس_أساس_سيستيم_تيست_ستيب": "tamilocrx.strhub.models.base.BaseSystem.test_step",
    "مكتبة_سترهوب_موديلس_أساس_أساس_سيستيم_فاليداتيون_ستيب": "tamilocrx.strhub.models.base.BaseSystem.validation_step",
    "مكتبة_سترهوب_موديلس_أساس_أساس_سيستيم_فاليداتيون_يبوتش_نهاية": "tamilocrx.strhub.models.base.BaseSystem.validation_epoch_end",
    "مكتبة_سترهوب_موديلس_أساس_أساس_سيستيم_فوروارد": "tamilocrx.strhub.models.base.BaseSystem.forward",
    "مكتبة_سترهوب_موديلس_أساس_أساس_سيستيم_فوروارد_لوجيتس_لوس": "tamilocrx.strhub.models.base.BaseSystem.forward_logits_loss",
    "مكتبة_سترهوب_موديلس_أساس_باتش_نتيجة": "tamilocrx.strhub.models.base.BatchResult",
    "مكتبة_سترهوب_موديلس_أساس_كروس_ينتروبي_سيستيم": "tamilocrx.strhub.models.base.CrossEntropySystem",
    "مكتبة_سترهوب_موديلس_أساس_كروس_ينتروبي_سيستيم_فوروارد_لوجيتس_لوس": "tamilocrx.strhub.models.base.CrossEntropySystem.forward_logits_loss",
    "مكتبة_سترهوب_موديلس_بارسيق_سيستيم_PAR_تسلسل": "tamilocrx.strhub.models.parseq.system.PARSeq",
    "مكتبة_سترهوب_موديلس_بارسيق_سيستيم_PAR_تسلسل_ترينينج_ستيب": "tamilocrx.strhub.models.parseq.system.PARSeq.training_step",
    "مكتبة_سترهوب_موديلس_بارسيق_سيستيم_PAR_تسلسل_جين_تجت_بيرمس": "tamilocrx.strhub.models.parseq.system.PARSeq.gen_tgt_perms",
    "مكتبة_سترهوب_موديلس_بارسيق_سيستيم_PAR_تسلسل_جينيرات_اتن_ماسكس": "tamilocrx.strhub.models.parseq.system.PARSeq.generate_attn_masks",
    "مكتبة_سترهوب_موديلس_بارسيق_سيستيم_PAR_تسلسل_ديكود": "tamilocrx.strhub.models.parseq.system.PARSeq.decode",
    "مكتبة_سترهوب_موديلس_بارسيق_سيستيم_PAR_تسلسل_فوروارد": "tamilocrx.strhub.models.parseq.system.PARSeq.forward",
    "مكتبة_سترهوب_موديلس_بارسيق_سيستيم_PAR_تسلسل_نو_ويغت_ديكي": "tamilocrx.strhub.models.parseq.system.PARSeq.no_weight_decay",
    "مكتبة_سترهوب_موديلس_بارسيق_سيستيم_PAR_تسلسل_ينكود": "tamilocrx.strhub.models.parseq.system.PARSeq.encode",
    "مكتبة_سترهوب_موديلس_بارسيق_مودوليس_توكين_يمبيدينج": "tamilocrx.strhub.models.parseq.modules.TokenEmbedding",
    "مكتبة_سترهوب_موديلس_بارسيق_مودوليس_توكين_يمبيدينج_فوروارد": "tamilocrx.strhub.models.parseq.modules.TokenEmbedding.forward",
    "مكتبة_سترهوب_موديلس_بارسيق_مودوليس_ديكودير": "tamilocrx.strhub.models.parseq.modules.Decoder",
    "مكتبة_سترهوب_موديلس_بارسيق_مودوليس_ديكودير_فوروارد": "tamilocrx.strhub.models.parseq.modules.Decoder.forward",
    "مكتبة_سترهوب_موديلس_بارسيق_مودوليس_ديكودير_لير": "tamilocrx.strhub.models.parseq.modules.DecoderLayer",
    "مكتبة_سترهوب_موديلس_بارسيق_مودوليس_ديكودير_لير_فوروارد": "tamilocrx.strhub.models.parseq.modules.DecoderLayer.forward",
    "مكتبة_سترهوب_موديلس_بارسيق_مودوليس_ديكودير_لير_فوروارد_تدفق": "tamilocrx.strhub.models.parseq.modules.DecoderLayer.forward_stream",
    "مكتبة_سترهوب_موديلس_بارسيق_مودوليس_ينكودير": "tamilocrx.strhub.models.parseq.modules.Encoder",
    "مكتبة_سترهوب_موديلس_بارسيق_مودوليس_ينكودير_فوروارد": "tamilocrx.strhub.models.parseq.modules.Encoder.forward",
    "مكتبة_سترهوب_موديلس_وتيلس_إنشاء_موديل": "tamilocrx.strhub.models.utils.create_model",
    "مكتبة_سترهوب_موديلس_وتيلس_بارس_موديل_ارجس": "tamilocrx.strhub.models.utils.parse_model_args",
    "مكتبة_سترهوب_موديلس_وتيلس_جلب_بريترينيد_ويغتس": "tamilocrx.strhub.models.utils.get_pretrained_weights",
    "مكتبة_سترهوب_موديلس_وتيلس_حمّل_فروم_تشيكبوينت": "tamilocrx.strhub.models.utils.load_from_checkpoint",
    "مكتبة_سترهوب_موديلس_وتيلس_ينفاليد_موديل_خطأ": "tamilocrx.strhub.models.utils.InvalidModelError",
    "مكتبة_سترهوب_موديلس_وتيلس_ينيت_ويغتس": "tamilocrx.strhub.models.utils.init_weights",
    "مكتبة_كرافت_نص_ديتيكتور_بريديكت_جلب_بريديكتيون": "tamilocrx.craft_text_detector.predict.get_prediction",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت": "tamilocrx.craft_text_detector.Craft",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_حمّل_ريفينينيت_موديل": "tamilocrx.craft_text_detector.Craft.load_refinenet_model",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_حمّل_كرافتنيت_موديل": "tamilocrx.craft_text_detector.Craft.load_craftnet_model",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_ديتيكت_نص": "tamilocrx.craft_text_detector.Craft.detect_text",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_وتيلس_ادجوست_نتيجة_كورديناتيس": "tamilocrx.craft_text_detector.craft_utils.adjustResultCoordinates",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_وتيلس_انسخ_حالة_قاموس": "tamilocrx.craft_text_detector.craft_utils.copyStateDict",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_وتيلس_جلب_بولي_كور": "tamilocrx.craft_text_detector.craft_utils.getPoly_core",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_وتيلس_جلب_ديت_بوكسيس": "tamilocrx.craft_text_detector.craft_utils.getDetBoxes",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_وتيلس_جلب_ديت_بوكسيس_كور": "tamilocrx.craft_text_detector.craft_utils.getDetBoxes_core",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_وتيلس_حمّل_ريفينينيت_موديل": "tamilocrx.craft_text_detector.craft_utils.load_refinenet_model",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_وتيلس_حمّل_كرافتنيت_موديل": "tamilocrx.craft_text_detector.craft_utils.load_craftnet_model",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_وتيلس_وارب_كورد": "tamilocrx.craft_text_detector.craft_utils.warpCoord",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_ونلود_ريفينينيت_موديل": "tamilocrx.craft_text_detector.Craft.unload_refinenet_model",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_ونلود_كرافتنيت_موديل": "tamilocrx.craft_text_detector.Craft.unload_craftnet_model",
    "مكتبة_كرافت_نص_ديتيكتور_ملف_وتيلس_إنشاء_دير": "tamilocrx.craft_text_detector.file_utils.create_dir",
    "مكتبة_كرافت_نص_ديتيكتور_ملف_وتيلس_جلب_فيليس": "tamilocrx.craft_text_detector.file_utils.get_files",
    "مكتبة_كرافت_نص_ديتيكتور_ملف_وتيلس_دونلود": "tamilocrx.craft_text_detector.file_utils.download",
    "مكتبة_كرافت_نص_ديتيكتور_ملف_وتيلس_ريكتيفي_بولي": "tamilocrx.craft_text_detector.file_utils.rectify_poly",
    "مكتبة_كرافت_نص_ديتيكتور_ملف_وتيلس_قائمة_فيليس": "tamilocrx.craft_text_detector.file_utils.list_files",
    "مكتبة_كرافت_نص_ديتيكتور_ملف_وتيلس_كروب_بولي": "tamilocrx.craft_text_detector.file_utils.crop_poly",
    "مكتبة_كرافت_نص_ديتيكتور_ملف_وتيلس_يكسبورت_ديتيكتيد_ريجيون": "tamilocrx.craft_text_detector.file_utils.export_detected_region",
    "مكتبة_كرافت_نص_ديتيكتور_ملف_وتيلس_يكسبورت_ديتيكتيد_ريجيونس": "tamilocrx.craft_text_detector.file_utils.export_detected_regions",
    "مكتبة_كرافت_نص_ديتيكتور_ملف_وتيلس_يكسبورت_يكسترا_ريسولتس": "tamilocrx.craft_text_detector.file_utils.export_extra_results",
    "مكتبة_كرافت_نص_ديتيكتور_موديلس_باسينيت_فج_16_بن_فج_16_بن": "tamilocrx.craft_text_detector.models.basenet.vgg16_bn.vgg16_bn",
    "مكتبة_كرافت_نص_ديتيكتور_موديلس_باسينيت_فج_16_بن_فج_16_بن_فوروارد": "tamilocrx.craft_text_detector.models.basenet.vgg16_bn.vgg16_bn.forward",
    "مكتبة_كرافت_نص_ديتيكتور_موديلس_باسينيت_فج_16_بن_ينيت_ويغتس": "tamilocrx.craft_text_detector.models.basenet.vgg16_bn.init_weights",
    "مكتبة_كرافت_نص_ديتيكتور_موديلس_كرافتنيت_داوبل_كونف": "tamilocrx.craft_text_detector.models.craftnet.double_conv",
    "مكتبة_كرافت_نص_ديتيكتور_موديلس_كرافتنيت_داوبل_كونف_فوروارد": "tamilocrx.craft_text_detector.models.craftnet.double_conv.forward",
    "مكتبة_كرافت_نص_ديتيكتور_موديلس_كرافتنيت_كرافت_نيت": "tamilocrx.craft_text_detector.models.craftnet.CraftNet",
    "مكتبة_كرافت_نص_ديتيكتور_موديلس_كرافتنيت_كرافت_نيت_فوروارد": "tamilocrx.craft_text_detector.models.craftnet.CraftNet.forward",
    "مكتبة_كرافت_نص_ديتيكتور_يماج_وتيلس_اقرأ_يماج": "tamilocrx.craft_text_detector.image_utils.read_image",
    "مكتبة_كرافت_نص_ديتيكتور_يماج_وتيلس_دينورماليز_متوسط_فاريانك": "tamilocrx.craft_text_detector.image_utils.denormalizeMeanVariance",
    "مكتبة_كرافت_نص_ديتيكتور_يماج_وتيلس_ريسيز_اسبيكت_راتيو": "tamilocrx.craft_text_detector.image_utils.resize_aspect_ratio",
    "مكتبة_كرافت_نص_ديتيكتور_يماج_وتيلس_كفت_2_هيتماب_يمج": "tamilocrx.craft_text_detector.image_utils.cvt2HeatmapImg",
    "مكتبة_كرافت_نص_ديتيكتور_يماج_وتيلس_نورماليز_متوسط_فاريانك": "tamilocrx.craft_text_detector.image_utils.normalizeMeanVariance",
    "مكتبة_وكر_OCR": "tamilocrx.ocr.OCR",
    "مكتبة_وكر_OCR_اقرأ_يماج_ينبوت": "tamilocrx.ocr.OCR.read_image_input",
    "مكتبة_وكر_OCR_اوتبوت_فورماتير": "tamilocrx.ocr.OCR.output_formatter",
    "مكتبة_وكر_OCR_بريديكت": "tamilocrx.ocr.OCR.predict",
    "مكتبة_وكر_OCR_جلب_ترانسفورم": "tamilocrx.ocr.OCR.get_transform",
    "مكتبة_وكر_OCR_حمّل_موديل": "tamilocrx.ocr.OCR.load_model",
    "مكتبة_وكر_OCR_ديكود_ملف_اسم": "tamilocrx.ocr.OCR.decode_file_name",
    "مكتبة_وكر_OCR_رتّب_بوكسيس": "tamilocrx.ocr.OCR.sort_bboxes",
    "مكتبة_وكر_OCR_كرافت_ديتيكت": "tamilocrx.ocr.OCR.craft_detect",
    "مكتبة_وكر_OCR_نص_ريكوجنيز_باتش": "tamilocrx.ocr.OCR.text_recognize_batch",
    "مكتبة_وكر_بارسيق_داتاسيت": "tamilocrx.ocr.ParseqDataset",
    "مكتبة_وكر_دونلود": "tamilocrx.ocr.download",
}

TAMILOCRX_CONSTS = {
    "مكتبة_سترهوب_بيانات_وتيلس_CTC_توكينيزير_BLANK": "tamilocrx.strhub.data.utils.CTCTokenizer.BLANK",
    "مكتبة_سترهوب_بيانات_وتيلس_توكينيزير_BOS": "tamilocrx.strhub.data.utils.Tokenizer.BOS",
    "مكتبة_سترهوب_بيانات_وتيلس_توكينيزير_EOS": "tamilocrx.strhub.data.utils.Tokenizer.EOS",
    "مكتبة_سترهوب_بيانات_وتيلس_توكينيزير_PAD": "tamilocrx.strhub.data.utils.Tokenizer.PAD",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_وتيلس_CRAFT_جدريف_URL": "tamilocrx.craft_text_detector.craft_utils.CRAFT_GDRIVE_URL",
    "مكتبة_كرافت_نص_ديتيكتور_كرافت_وتيلس_ريفينينيت_جدريف_URL": "tamilocrx.craft_text_detector.craft_utils.REFINENET_GDRIVE_URL",
}

IMPORT_MODULES = ['tamilocrx', 'tamilocrx.craft_text_detector', 'tamilocrx.craft_text_detector.craft_utils', 'tamilocrx.craft_text_detector.file_utils', 'tamilocrx.craft_text_detector.image_utils', 'tamilocrx.craft_text_detector.models.basenet.vgg16_bn', 'tamilocrx.craft_text_detector.models.craftnet', 'tamilocrx.craft_text_detector.predict', 'tamilocrx.ocr', 'tamilocrx.strhub.data.utils', 'tamilocrx.strhub.models.base', 'tamilocrx.strhub.models.parseq.modules', 'tamilocrx.strhub.models.parseq.system', 'tamilocrx.strhub.models.utils']
IMPORT_CHECK = r"(?<![\w.])(?:tamilocrx)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

TAMILOCRX_HELP = [
    "# tamilocrx - مكتبة tamilocrx للغة APL",
]

_TAMILOCRX_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _tamilocrx_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in TAMILOCRX_CONSTS:
        return TAMILOCRX_CONSTS[word]
    if word in TAMILOCRX_FUNCS:
        return TAMILOCRX_FUNCS[word] + (open_paren or "")
    return match.group(0)


def TAMILOCRX_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _TAMILOCRX_TOKEN.sub(_tamilocrx_replace, text)
