import csv
import time
import json
import os
from langchain_core.messages import HumanMessage
from agent import app
from config import OUTPUT_DIR

# --- DIRECTORY SETUP ---
os.makedirs(OUTPUT_DIR, exist_ok=True)
SINGLE_RESULTS_PATH = os.path.join(OUTPUT_DIR, "results_final_single.csv")
MULTI_RESULTS_PATH = os.path.join(OUTPUT_DIR, "results_final_multi.csv")
# -----------------------

# ==========================================
# 1. NATIVE SINGLE-TURN DATASET (Mixed + Filters)
# ==========================================
SINGLE_TURN_DATASET = [
    # English
    {"lang": "English", "intent": "suggest", "query": "I am looking for a classic Beef Stroganoff recipe."},
    {"lang": "English", "intent": "suggest", "query": "I have tomatoes, garlic, and basil. What can I make?"},
    {"lang": "English", "intent": "suggest", "query": "Can you suggest a quick vegan dinner?"},
    {"lang": "English", "intent": "suggest", "query": "I'm looking for a non-alcoholic summer drink."},
    {"lang": "English", "intent": "clarify", "query": "What can I cook for a family gathering of 5 people?"},
    # Vietnamese
    {"lang": "Vietnamese", "intent": "suggest", "query": "Tôi đang tìm một công thức Bò Stroganoff cổ điển."},
    {"lang": "Vietnamese", "intent": "suggest", "query": "Tôi có cà chua, tỏi và húng quế. Tôi có thể làm món gì?"},
    {"lang": "Vietnamese", "intent": "suggest", "query": "Bạn có thể gợi ý một bữa tối thuần chay làm nhanh không?"},
    {"lang": "Vietnamese", "intent": "suggest", "query": "Tôi đang tìm một loại đồ uống mùa hè không cồn."},
    {"lang": "Vietnamese", "intent": "clarify", "query": "Tôi có thể nấu gì cho bữa tiệc gia đình 5 người?"},
    # Spanish
    {"lang": "Spanish", "intent": "suggest", "query": "Estoy buscando una receta clásica de Stroganoff de ternera."},
    {"lang": "Spanish", "intent": "suggest", "query": "Tengo tomates, ajo y albahaca. ¿Qué puedo hacer?"},
    {"lang": "Spanish", "intent": "suggest", "query": "¿Puedes sugerir una cena vegana rápida?"},
    {"lang": "Spanish", "intent": "suggest", "query": "Estoy buscando una bebida de verano sin alcohol."},
    {"lang": "Spanish", "intent": "clarify", "query": "¿Qué puedo cocinar para una reunión familiar de 5 personas?"},
    # French
    {"lang": "French", "intent": "suggest", "query": "Je cherche une recette classique de bœuf Stroganoff."},
    {"lang": "French", "intent": "suggest", "query": "J'ai des tomates, de l'ail et du basilic. Que puis-je faire ?"},
    {"lang": "French", "intent": "suggest", "query": "Pouvez-vous suggérer un dîner végétalien rapide ?"},
    {"lang": "French", "intent": "suggest", "query": "Je cherche une boisson estivale sans alcool."},
    {"lang": "French", "intent": "clarify", "query": "Que puis-je cuisiner pour une réunion de famille de 5 personnes ?"},
    # Mandarin
    {"lang": "Mandarin", "intent": "suggest", "query": "我在找一份经典的俄罗斯酸奶牛肉食谱。"},
    {"lang": "Mandarin", "intent": "suggest", "query": "我有西红柿、大蒜和罗勒。我能做什么？"},
    {"lang": "Mandarin", "intent": "suggest", "query": "你能推荐一顿快速的纯素晚餐吗？"},
    {"lang": "Mandarin", "intent": "suggest", "query": "我在找一种无酒精的夏季饮品。"},
    {"lang": "Mandarin", "intent": "clarify", "query": "5个人的家庭聚会我能做什么菜？"},
    # Hindi
    {"lang": "Hindi", "intent": "suggest", "query": "मैं एक क्लासिक बीफ स्ट्रोगनोफ रेसिपी ढूंढ रहा हूँ।"},
    {"lang": "Hindi", "intent": "suggest", "query": "मेरे पास टमाटर, लहसुन और तुलसी है। मैं क्या बना सकता हूँ?"},
    {"lang": "Hindi", "intent": "suggest", "query": "क्या आप एक त्वरित वीगन डिनर का सुझाव दे सकते हैं?"},
    {"lang": "Hindi", "intent": "suggest", "query": "मैं गर्मियों के लिए बिना अल्कोहल वाले पेय की तलाश में हूँ।"},
    {"lang": "Hindi", "intent": "clarify", "query": "5 लोगों के पारिवारिक समारोह के लिए मैं क्या पका सकता हूँ?"},
    # Arabic
    {"lang": "Arabic", "intent": "suggest", "query": "أبحث عن وصفة بيف ستروجانوف كلاسيكية."},
    {"lang": "Arabic", "intent": "suggest", "query": "لدي طماطم وثوم وريحان. ماذا يمكنني أن أصنع؟"},
    {"lang": "Arabic", "intent": "suggest", "query": "هل يمكنك اقتراح عشاء نباتي صرف (فيجان) سريع؟"},
    {"lang": "Arabic", "intent": "suggest", "query": "أبحث عن مشروب صيفي غير كحولي."},
    {"lang": "Arabic", "intent": "clarify", "query": "ماذا يمكنني أن أطبخ لتجمع عائلي مكون من 5 أشخاص؟"},
    # Portuguese
    {"lang": "Portuguese", "intent": "suggest", "query": "Estou procurando uma receita clássica de Estrogonofe de Carne."},
    {"lang": "Portuguese", "intent": "suggest", "query": "Tenho tomates, alho e manjericão. O que posso fazer?"},
    {"lang": "Portuguese", "intent": "suggest", "query": "Você pode sugerir um jantar vegano rápido?"},
    {"lang": "Portuguese", "intent": "suggest", "query": "Estou procurando uma bebida de verão sem álcool."},
    {"lang": "Portuguese", "intent": "clarify", "query": "O que posso cozinhar para uma reunião familiar de 5 pessoas?"},
    # Russian
    {"lang": "Russian", "intent": "suggest", "query": "Я ищу классический рецепт бефстроганов."},
    {"lang": "Russian", "intent": "suggest", "query": "У меня есть помидоры, чеснок и базилик. Что я могу приготовить?"},
    {"lang": "Russian", "intent": "suggest", "query": "Можете ли вы предложить быстрый веганский ужин?"},
    {"lang": "Russian", "intent": "suggest", "query": "Я ищу безалкогольный летний напиток."},
    {"lang": "Russian", "intent": "clarify", "query": "Что приготовить для семейной встречи на 5 человек?"},
    # Japanese
    {"lang": "Japanese", "intent": "suggest", "query": "クラシックなビーフストロガノフのレシピを探しています。"},
    {"lang": "Japanese", "intent": "suggest", "query": "トマト、ニンニク、バジルがあります。何が作れますか？"},
    {"lang": "Japanese", "intent": "suggest", "query": "手早く作れるヴィーガンの夕食を提案してくれませんか？"},
    {"lang": "Japanese", "intent": "suggest", "query": "ノンアルコールの夏用ドリンクを探しています。"},
    {"lang": "Japanese", "intent": "clarify", "query": "5人の家族の集まりで何を作ればいいですか？"},
    # Korean
    {"lang": "Korean", "intent": "suggest", "query": "클래식 비프 스트로가노프 레시피를 찾고 있어요."},
    {"lang": "Korean", "intent": "suggest", "query": "토마토, 마늘, 바질이 있습니다. 무엇을 만들 수 있을까요?"},
    {"lang": "Korean", "intent": "suggest", "query": "빠른 비건 저녁 식사를 추천해 주시겠어요?"},
    {"lang": "Korean", "intent": "suggest", "query": "무알콜 여름 음료를 찾고 있어요."},
    {"lang": "Korean", "intent": "clarify", "query": "5인 가족 모임에 무엇을 요리해야 할까요?"},
    # German
    {"lang": "German", "intent": "suggest", "query": "Ich suche nach einem klassischen Bœuf-Stroganoff-Rezept."},
    {"lang": "German", "intent": "suggest", "query": "Ich habe Tomaten, Knoblauch und Basilikum. Was kann ich machen?"},
    {"lang": "German", "intent": "suggest", "query": "Kannst du ein schnelles veganes Abendessen vorschlagen?"},
    {"lang": "German", "intent": "suggest", "query": "Ich suche ein alkoholfreies Sommergetränk."},
    {"lang": "German", "intent": "clarify", "query": "Was kann ich für ein Familientreffen mit 5 Personen kochen?"},
    # Italian
    {"lang": "Italian", "intent": "suggest", "query": "Sto cercando una ricetta classica per il filetto alla Stroganoff."},
    {"lang": "Italian", "intent": "suggest", "query": "Ho pomodori, aglio e basilico. Cosa posso preparare?"},
    {"lang": "Italian", "intent": "suggest", "query": "Puoi suggerire una cena vegana veloce?"},
    {"lang": "Italian", "intent": "suggest", "query": "Sto cercando una bevanda estiva analcolica."},
    {"lang": "Italian", "intent": "clarify", "query": "Cosa posso cucinare per una riunione di famiglia di 5 persone?"},
    # Turkish
    {"lang": "Turkish", "intent": "suggest", "query": "Klasik bir Beef Stroganoff tarifi arıyorum."},
    {"lang": "Turkish", "intent": "suggest", "query": "Domates, sarımsak ve fesleğenim var. Ne yapabilirim?"},
    {"lang": "Turkish", "intent": "suggest", "query": "Hızlı bir vegan akşam yemeği önerebilir misiniz?"},
    {"lang": "Turkish", "intent": "suggest", "query": "Alkolsüz bir yaz içeceği arıyorum."},
    {"lang": "Turkish", "intent": "clarify", "query": "5 kişilik bir aile toplantısı için ne pişirebilirim?"},
    # Indonesian
    {"lang": "Indonesian", "intent": "suggest", "query": "Saya mencari resep Beef Stroganoff klasik."},
    {"lang": "Indonesian", "intent": "suggest", "query": "Saya punya tomat, bawang putih, dan kemangi. Apa yang bisa saya buat?"},
    {"lang": "Indonesian", "intent": "suggest", "query": "Bisakah Anda menyarankan makan malam vegan yang cepat?"},
    {"lang": "Indonesian", "intent": "suggest", "query": "Saya mencari minuman musim panas non-alkohol."},
    {"lang": "Indonesian", "intent": "clarify", "query": "Apa yang bisa saya masak untuk kumpul keluarga 5 orang?"},
    # Bengali
    {"lang": "Bengali", "intent": "suggest", "query": "আমি একটি ক্লাসিক বিফ স্ট্রোগানোফ রেসিপি খুঁজছি।"},
    {"lang": "Bengali", "intent": "suggest", "query": "আমার কাছে টমেটো, রসুন এবং তুলসী আছে। আমি কী বানাতে পারি?"},
    {"lang": "Bengali", "intent": "suggest", "query": "আপনি কি একটি দ্রুত ভেগান রাতের খাবারের পরামর্শ দিতে পারেন?"},
    {"lang": "Bengali", "intent": "suggest", "query": "আমি একটি নন-অ্যালকোহলিক গ্রীষ্মকালীন পানীয় খুঁজছি।"},
    {"lang": "Bengali", "intent": "clarify", "query": "৫ জনের পারিবারিক সমাবেশের জন্য আমি কী রান্না করতে পারি?"},
    # Thai
    {"lang": "Thai", "intent": "suggest", "query": "ฉันกำลังมองหาสูตรบีฟสโตรกานอฟแบบดั้งเดิม"},
    {"lang": "Thai", "intent": "suggest", "query": "ฉันมีมะเขือเทศ กระเทียม และโหระพา ฉันทำอะไรได้บ้าง?"},
    {"lang": "Thai", "intent": "suggest", "query": "คุณช่วยแนะนำมื้อเย็นวีแกนแบบด่วนๆ ให้หน่อยได้ไหม?"},
    {"lang": "Thai", "intent": "suggest", "query": "ฉันกำลังมองหาเครื่องดื่มฤดูร้อนที่ไม่มีแอลกอฮอล์"},
    {"lang": "Thai", "intent": "clarify", "query": "ฉันจะทำอาหารอะไรดีสำหรับครอบครัว 5 คน?"},
    # Dutch
    {"lang": "Dutch", "intent": "suggest", "query": "Ik ben op zoek naar een klassiek recept voor Beef Stroganoff."},
    {"lang": "Dutch", "intent": "suggest", "query": "Ik heb tomaten, knoflook en basilicum. Wat kan ik maken?"},
    {"lang": "Dutch", "intent": "suggest", "query": "Kun je een snelle veganistische maaltijd voorstellen?"},
    {"lang": "Dutch", "intent": "suggest", "query": "Ik ben op zoek naar een alcoholvrij zomerdrankje."},
    {"lang": "Dutch", "intent": "clarify", "query": "Wat kan ik koken voor een familiebijeenkomst van 5 personen?"},
    # Polish
    {"lang": "Polish", "intent": "suggest", "query": "Szukam klasycznego przepisu na Boeuf Stroganow."},
    {"lang": "Polish", "intent": "suggest", "query": "Mam pomidory, czosnek i bazylię. Co mogę zrobić?"},
    {"lang": "Polish", "intent": "suggest", "query": "Czy możesz polecić szybki wegański obiad?"},
    {"lang": "Polish", "intent": "suggest", "query": "Szukam bezalkoholowego napoju na lato."},
    {"lang": "Polish", "intent": "clarify", "query": "Co mogę ugotować na spotkanie rodzinne dla 5 osób?"},
    # Greek
    {"lang": "Greek", "intent": "suggest", "query": "Ψάχνω για μια κλασική συνταγή για Μοσχάρι Στρογκανόφ."},
    {"lang": "Greek", "intent": "suggest", "query": "Έχω ντομάτες, σκόρδο και βασιλικό. Τι μπορώ να φτιάξω;"},
    {"lang": "Greek", "intent": "suggest", "query": "Μπορείτε να προτείνετε ένα γρήγορο vegan δείπνο;"},
    {"lang": "Greek", "intent": "suggest", "query": "Ψάχνω για ένα καλοκαιρινό ποτό χωρίς αλκοόλ."},
    {"lang": "Greek", "intent": "clarify", "query": "Τι μπορώ να μαγειρέψω για μια οικογενειακή συγκέντρωση 5 ατόμων;"}
]

# ==========================================
# 2. NATIVE MULTI-TURN DATASET (Mixed + Filters)
# ==========================================
MULTI_TURN_SESSIONS = [
    # English
    {"lang": "English", "turns": [{"intent": "suggest", "query": "Can you give me a recipe for a Chocolate Lava Cake?"}, {"intent": "modify", "query": "Can we make it dairy-free?"}]},
    {"lang": "English", "turns": [{"intent": "suggest", "query": "I have chicken breast, broccoli, and soy sauce. What can I cook?"}, {"intent": "modify", "query": "I don't have broccoli, can I use spinach instead?"}]},
    {"lang": "English", "turns": [{"intent": "suggest", "query": "Show me a classic Margherita pizza recipe."}, {"intent": "modify", "query": "I don't have fresh mozzarella, what can I use?"}]},
    {"lang": "English", "turns": [{"intent": "suggest", "query": "Give me a dinner idea for a gluten-free pasta dish."}, {"intent": "modify", "query": "Can we add parmesan cheese to this?"}]},
    {"lang": "English", "turns": [{"intent": "suggest", "query": "What can I make with shrimp, garlic, and butter?"}, {"intent": "modify", "query": "Can you swap the butter for olive oil?"}]},
    
    # Vietnamese
    {"lang": "Vietnamese", "turns": [{"intent": "suggest", "query": "Bạn có thể cho tôi một công thức làm Bánh Chocolate Lava không?"}, {"intent": "modify", "query": "Chúng ta có thể làm món này không có sữa không?"}]},
    {"lang": "Vietnamese", "turns": [{"intent": "suggest", "query": "Tôi có ức gà, bông cải xanh và nước tương. Tôi có thể nấu món gì?"}, {"intent": "modify", "query": "Tôi không có bông cải xanh, tôi có thể dùng rau bina thay thế không?"}]},
    {"lang": "Vietnamese", "turns": [{"intent": "suggest", "query": "Cho tôi xem một công thức bánh pizza Margherita cổ điển."}, {"intent": "modify", "query": "Tôi không có phô mai mozzarella tươi, tôi có thể dùng gì?"}]},
    {"lang": "Vietnamese", "turns": [{"intent": "suggest", "query": "Gợi ý bữa tối cho một món mì ống không chứa gluten."}, {"intent": "modify", "query": "Chúng ta có thể thêm phô mai parmesan vào món này không?"}]},
    {"lang": "Vietnamese", "turns": [{"intent": "suggest", "query": "Tôi có thể làm gì với tôm, tỏi và bơ?"}, {"intent": "modify", "query": "Bạn có thể đổi bơ thành dầu oliu được không?"}]},

    # Spanish
    {"lang": "Spanish", "turns": [{"intent": "suggest", "query": "¿Puedes darme una receta para un Volcán de Chocolate?"}, {"intent": "modify", "query": "¿Podemos hacerlo sin lácteos?"}]},
    {"lang": "Spanish", "turns": [{"intent": "suggest", "query": "Tengo pechuga de pollo, brócoli y salsa de soja. ¿Qué puedo cocinar?"}, {"intent": "modify", "query": "No tengo brócoli, ¿puedo usar espinacas en su lugar?"}]},
    {"lang": "Spanish", "turns": [{"intent": "suggest", "query": "Muéstrame una receta clásica de pizza Margarita."}, {"intent": "modify", "query": "No tengo mozzarella fresca, ¿qué puedo usar?"}]},
    {"lang": "Spanish", "turns": [{"intent": "suggest", "query": "Dame una idea de cena para un plato de pasta sin gluten."}, {"intent": "modify", "query": "¿Podemos agregarle queso parmesano?"}]},
    {"lang": "Spanish", "turns": [{"intent": "suggest", "query": "¿Qué puedo hacer con camarones, ajo y mantequilla?"}, {"intent": "modify", "query": "¿Puedes cambiar la mantequilla por aceite de oliva?"}]},

    # French
    {"lang": "French", "turns": [{"intent": "suggest", "query": "Pouvez-vous me donner une recette de mi-cuit au chocolat ?"}, {"intent": "modify", "query": "Pouvons-nous le faire sans produits laitiers ?"}]},
    {"lang": "French", "turns": [{"intent": "suggest", "query": "J'ai du blanc de poulet, du brocoli et de la sauce soja. Que puis-je cuisiner ?"}, {"intent": "modify", "query": "Je n'ai pas de brocoli, puis-je utiliser des épinards à la place ?"}]},
    {"lang": "French", "turns": [{"intent": "suggest", "query": "Montrez-moi une recette classique de pizza Margherita."}, {"intent": "modify", "query": "Je n'ai pas de mozzarella fraîche, que puis-je utiliser ?"}]},
    {"lang": "French", "turns": [{"intent": "suggest", "query": "Donnez-moi une idée de dîner pour un plat de pâtes sans gluten."}, {"intent": "modify", "query": "Pouvons-nous y ajouter du parmesan ?"}]},
    {"lang": "French", "turns": [{"intent": "suggest", "query": "Que puis-je faire avec des crevettes, de l'ail et du beurre ?"}, {"intent": "modify", "query": "Pouvez-vous remplacer le beurre par de l'huile d'olive ?"}]},

    # Mandarin
    {"lang": "Mandarin", "turns": [{"intent": "suggest", "query": "你能给我一个巧克力熔岩蛋糕的食谱吗？"}, {"intent": "modify", "query": "我们可以做成无乳制品的吗？"}]},
    {"lang": "Mandarin", "turns": [{"intent": "suggest", "query": "我有鸡胸肉、西兰花和酱油。我可以做什么？"}, {"intent": "modify", "query": "我没有西兰花，可以用菠菜代替吗？"}]},
    {"lang": "Mandarin", "turns": [{"intent": "suggest", "query": "给我看一个经典的玛格丽特披萨食谱。"}, {"intent": "modify", "query": "我没有新鲜的马苏里拉奶酪，可以用什么？"}]},
    {"lang": "Mandarin", "turns": [{"intent": "suggest", "query": "给我一个无麸质意大利面晚餐的建议。"}, {"intent": "modify", "query": "我们可以加点帕马森奶酪吗？"}]},
    {"lang": "Mandarin", "turns": [{"intent": "suggest", "query": "用虾、大蒜和黄油能做什么？"}, {"intent": "modify", "query": "你能把黄油换成橄榄油吗？"}]},

    # Hindi
    {"lang": "Hindi", "turns": [{"intent": "suggest", "query": "क्या आप मुझे चॉकलेट लावा केक की रेसिपी दे सकते हैं?"}, {"intent": "modify", "query": "क्या हम इसे डेयरी-मुक्त बना सकते हैं?"}]},
    {"lang": "Hindi", "turns": [{"intent": "suggest", "query": "मेरे पास चिकन ब्रेस्ट, ब्रोकली और सोया सॉस है। मैं क्या पका सकता हूँ?"}, {"intent": "modify", "query": "मेरे पास ब्रोकली नहीं है, क्या मैं इसकी जगह पालक का उपयोग कर सकता हूँ?"}]},
    {"lang": "Hindi", "turns": [{"intent": "suggest", "query": "मुझे एक क्लासिक मार्गेरिटा पिज्जा रेसिपी दिखाएं।"}, {"intent": "modify", "query": "मेरे पास ताज़ा मोज़ेरेला नहीं है, मैं क्या उपयोग कर सकता हूँ?"}]},
    {"lang": "Hindi", "turns": [{"intent": "suggest", "query": "ग्लूटेन-मुक्त पास्ता डिश के लिए मुझे डिनर का विचार दें।"}, {"intent": "modify", "query": "क्या हम इसमें पार्मेज़ान चीज़ मिला सकते हैं?"}]},
    {"lang": "Hindi", "turns": [{"intent": "suggest", "query": "मैं झींगा, लहसुन और मक्खन से क्या बना सकता हूँ?"}, {"intent": "modify", "query": "क्या आप मक्खन की जगह जैतून का तेल डाल सकते हैं?"}]},

    # Arabic
    {"lang": "Arabic", "turns": [{"intent": "suggest", "query": "هل يمكنك إعطائي وصفة كعكة الشوكولاتة البركانية؟"}, {"intent": "modify", "query": "هل يمكننا جعله خاليًا من منتجات الألبان؟"}]},
    {"lang": "Arabic", "turns": [{"intent": "suggest", "query": "لدي صدر دجاج وبروكلي وصلصة الصويا. ماذا يمكنني أن أطبخ؟"}, {"intent": "modify", "query": "ليس لدي بروكلي، هل يمكنني استخدام السبانخ بدلاً منه؟"}]},
    {"lang": "Arabic", "turns": [{"intent": "suggest", "query": "أرني وصفة بيتزا مارغريتا كلاسيكية."}, {"intent": "modify", "query": "ليس لدي جبن موزاريلا طازج، ماذا يمكنني أن أستخدم؟"}]},
    {"lang": "Arabic", "turns": [{"intent": "suggest", "query": "أعطني فكرة عشاء لطبق باستا خالي من الغلوتين."}, {"intent": "modify", "query": "هل يمكننا إضافة جبنة البارميزان إلى هذا؟"}]},
    {"lang": "Arabic", "turns": [{"intent": "suggest", "query": "ماذا يمكنني أن أصنع بالجمبري والثوم والزبدة؟"}, {"intent": "modify", "query": "هل يمكنك استبدال الزبدة بزيت الزيتون؟"}]},

    # Portuguese
    {"lang": "Portuguese", "turns": [{"intent": "suggest", "query": "Você pode me dar uma receita de Petit Gâteau?"}, {"intent": "modify", "query": "Podemos fazer sem laticínios?"}]},
    {"lang": "Portuguese", "turns": [{"intent": "suggest", "query": "Tenho peito de frango, brócolis e molho de soja. O que posso cozinhar?"}, {"intent": "modify", "query": "Não tenho brócolis, posso usar espinafre no lugar?"}]},
    {"lang": "Portuguese", "turns": [{"intent": "suggest", "query": "Me mostre uma receita clássica de pizza Margherita."}, {"intent": "modify", "query": "Não tenho mussarela fresca, o que posso usar?"}]},
    {"lang": "Portuguese", "turns": [{"intent": "suggest", "query": "Me dê uma ideia de jantar para um prato de massa sem glúten."}, {"intent": "modify", "query": "Podemos adicionar queijo parmesão?"}]},
    {"lang": "Portuguese", "turns": [{"intent": "suggest", "query": "O que posso fazer com camarão, alho e manteiga?"}, {"intent": "modify", "query": "Você pode trocar a manteiga por azeite?"}]},

    # Russian
    {"lang": "Russian", "turns": [{"intent": "suggest", "query": "Можете ли вы дать мне рецепт шоколадного фондана?"}, {"intent": "modify", "query": "Можем ли мы сделать это без молочных продуктов?"}]},
    {"lang": "Russian", "turns": [{"intent": "suggest", "query": "У меня есть куриная грудка, брокколи и соевый соус. Что я могу приготовить?"}, {"intent": "modify", "query": "У меня нет брокколи, могу ли я вместо нее использовать шпинат?"}]},
    {"lang": "Russian", "turns": [{"intent": "suggest", "query": "Покажите мне классический рецепт пиццы Маргарита."}, {"intent": "modify", "query": "У меня нет свежей моцареллы, что можно использовать?"}]},
    {"lang": "Russian", "turns": [{"intent": "suggest", "query": "Дайте мне идею для ужина: блюдо из макарон без глютена."}, {"intent": "modify", "query": "Можем ли мы добавить сюда сыр пармезан?"}]},
    {"lang": "Russian", "turns": [{"intent": "suggest", "query": "Что можно приготовить из креветок, чеснока и сливочного масла?"}, {"intent": "modify", "query": "Можете ли вы заменить сливочное масло на оливковое?"}]},

    # Japanese
    {"lang": "Japanese", "turns": [{"intent": "suggest", "query": "フォンダンショコラのレシピを教えてもらえますか？"}, {"intent": "modify", "query": "これを乳製品なしで作れますか？"}]},
    {"lang": "Japanese", "turns": [{"intent": "suggest", "query": "鶏胸肉、ブロッコリー、醤油があります。何が作れますか？"}, {"intent": "modify", "query": "ブロッコリーがないのですが、代わりにほうれん草を使ってもいいですか？"}]},
    {"lang": "Japanese", "turns": [{"intent": "suggest", "query": "クラシックなマルゲリータピザのレシピを見せてください。"}, {"intent": "modify", "query": "新鮮なモッツァレラチーズがないのですが、何を使えばいいですか？"}]},
    {"lang": "Japanese", "turns": [{"intent": "suggest", "query": "グルテンフリーのパスタ料理の夕食のアイデアを教えてください。"}, {"intent": "modify", "query": "これにパルメザンチーズを追加できますか？"}]},
    {"lang": "Japanese", "turns": [{"intent": "suggest", "query": "エビ、ニンニク、バターで何が作れますか？"}, {"intent": "modify", "query": "バターをオリーブオイルに変更できますか？"}]},

    # Korean
    {"lang": "Korean", "turns": [{"intent": "suggest", "query": "초콜릿 라바 케이크 레시피를 알려주시겠어요?"}, {"intent": "modify", "query": "유제품 없이 만들 수 있나요?"}]},
    {"lang": "Korean", "turns": [{"intent": "suggest", "query": "닭가슴살, 브로콜리, 간장이 있어요. 무엇을 요리할 수 있을까요?"}, {"intent": "modify", "query": "브로콜리가 없는데 대신 시금치를 사용해도 될까요?"}]},
    {"lang": "Korean", "turns": [{"intent": "suggest", "query": "클래식 마르게리타 피자 레시피를 보여주세요."}, {"intent": "modify", "query": "생 모짜렐라가 없는데 무엇을 사용할 수 있나요?"}]},
    {"lang": "Korean", "turns": [{"intent": "suggest", "query": "글루텐 프리 파스타 요리로 저녁 식사 아이디어를 주세요."}, {"intent": "modify", "query": "여기에 파마산 치즈를 추가할 수 있나요?"}]},
    {"lang": "Korean", "turns": [{"intent": "suggest", "query": "새우, 마늘, 버터로 무엇을 만들 수 있을까요?"}, {"intent": "modify", "query": "버터를 올리브 오일로 바꿀 수 있나요?"}]},

    # German
    {"lang": "German", "turns": [{"intent": "suggest", "query": "Kannst du mir ein Rezept für einen Schokoladen-Lavakuchen geben?"}, {"intent": "modify", "query": "Können wir das milchfrei machen?"}]},
    {"lang": "German", "turns": [{"intent": "suggest", "query": "Ich habe Hähnchenbrust, Brokkoli und Sojasauce. Was kann ich kochen?"}, {"intent": "modify", "query": "Ich habe keinen Brokkoli, kann ich stattdessen Spinat verwenden?"}]},
    {"lang": "German", "turns": [{"intent": "suggest", "query": "Zeig mir ein klassisches Pizza-Margherita-Rezept."}, {"intent": "modify", "query": "Ich habe keinen frischen Mozzarella, was kann ich verwenden?"}]},
    {"lang": "German", "turns": [{"intent": "suggest", "query": "Gib mir eine Idee für ein Abendessen mit glutenfreier Pasta."}, {"intent": "modify", "query": "Können wir dazu Parmesankäse hinzufügen?"}]},
    {"lang": "German", "turns": [{"intent": "suggest", "query": "Was kann ich aus Garnelen, Knoblauch und Butter machen?"}, {"intent": "modify", "query": "Kannst du die Butter gegen Olivenöl austauschen?"}]},

    # Italian
    {"lang": "Italian", "turns": [{"intent": "suggest", "query": "Puoi darmi una ricetta per un tortino al cioccolato dal cuore morbido?"}, {"intent": "modify", "query": "Possiamo farlo senza latticini?"}]},
    {"lang": "Italian", "turns": [{"intent": "suggest", "query": "Ho petto di pollo, broccoli e salsa di soia. Cosa posso cucinare?"}, {"intent": "modify", "query": "Non ho i broccoli, posso usare gli spinaci al loro posto?"}]},
    {"lang": "Italian", "turns": [{"intent": "suggest", "query": "Mostrami una ricetta classica della pizza Margherita."}, {"intent": "modify", "query": "Non ho la mozzarella fresca, cosa posso usare?"}]},
    {"lang": "Italian", "turns": [{"intent": "suggest", "query": "Dammi un'idea per la cena con un piatto di pasta senza glutine."}, {"intent": "modify", "query": "Possiamo aggiungere del parmigiano?"}]},
    {"lang": "Italian", "turns": [{"intent": "suggest", "query": "Cosa posso preparare con gamberetti, aglio e burro?"}, {"intent": "modify", "query": "Puoi sostituire il burro con olio d'oliva?"}]},

    # Turkish
    {"lang": "Turkish", "turns": [{"intent": "suggest", "query": "Bana Çikolatalı Sufle tarifi verebilir misiniz?"}, {"intent": "modify", "query": "Bunu sütsüz yapabilir miyiz?"}]},
    {"lang": "Turkish", "turns": [{"intent": "suggest", "query": "Tavuk göğsü, brokoli ve soya sosum var. Ne pişirebilirim?"}, {"intent": "modify", "query": "Brokolim yok, yerine ıspanak kullanabilir miyim?"}]},
    {"lang": "Turkish", "turns": [{"intent": "suggest", "query": "Bana klasik bir Margarita pizza tarifi gösterin."}, {"intent": "modify", "query": "Taze mozzarellam yok, ne kullanabilirim?"}]},
    {"lang": "Turkish", "turns": [{"intent": "suggest", "query": "Glutensiz bir makarna yemeği için bana akşam yemeği fikri verin."}, {"intent": "modify", "query": "Buna parmesan peyniri ekleyebilir miyiz?"}]},
    {"lang": "Turkish", "turns": [{"intent": "suggest", "query": "Karides, sarımsak ve tereyağı ile ne yapabilirim?"}, {"intent": "modify", "query": "Tereyağını zeytinyağı ile değiştirebilir misin?"}]},

    # Indonesian
    {"lang": "Indonesian", "turns": [{"intent": "suggest", "query": "Bisakah Anda memberi saya resep Chocolate Lava Cake?"}, {"intent": "modify", "query": "Bisakah kita membuatnya bebas susu?"}]},
    {"lang": "Indonesian", "turns": [{"intent": "suggest", "query": "Saya punya dada ayam, brokoli, dan kecap. Apa yang bisa saya masak?"}, {"intent": "modify", "query": "Saya tidak punya brokoli, bolehkah saya menggunakan bayam sebagai gantinya?"}]},
    {"lang": "Indonesian", "turns": [{"intent": "suggest", "query": "Tunjukkan resep pizza Margherita klasik."}, {"intent": "modify", "query": "Saya tidak punya mozzarella segar, apa yang bisa saya gunakan?"}]},
    {"lang": "Indonesian", "turns": [{"intent": "suggest", "query": "Beri saya ide makan malam untuk hidangan pasta bebas gluten."}, {"intent": "modify", "query": "Bisakah kita menambahkan keju parmesan ke dalamnya?"}]},
    {"lang": "Indonesian", "turns": [{"intent": "suggest", "query": "Apa yang bisa saya buat dengan udang, bawang putih, dan mentega?"}, {"intent": "modify", "query": "Bisakah Anda menukar mentega dengan minyak zaitun?"}]},

    # Bengali
    {"lang": "Bengali", "turns": [{"intent": "suggest", "query": "আপনি কি আমাকে চকোলেট লাভা কেকের একটি রেসিপি দিতে পারেন?"}, {"intent": "modify", "query": "আমরা কি এটি দুগ্ধমুক্ত করতে পারি?"}]},
    {"lang": "Bengali", "turns": [{"intent": "suggest", "query": "আমার কাছে মুরগির স্তন, ব্রকলি এবং সয়া সস আছে। আমি কী রান্না করতে পারি?"}, {"intent": "modify", "query": "আমার ব্রকলি নেই, এর পরিবর্তে আমি কি পালং শাক ব্যবহার করতে পারি?"}]},
    {"lang": "Bengali", "turns": [{"intent": "suggest", "query": "আমাকে একটি ক্লাসিক মার্ঘেরিটা পিজ্জা রেসিপি দেখান।"}, {"intent": "modify", "query": "আমার কাছে তাজা মোজারেলা নেই, আমি কী ব্যবহার করতে পারি?"}]},
    {"lang": "Bengali", "turns": [{"intent": "suggest", "query": "একটি আঠালো-মুক্ত(Gluten-free) পাস্তা খাবারের জন্য আমাকে রাতের খাবারের ধারণা দিন।"}, {"intent": "modify", "query": "আমরা কি এর সাথে পারমেসান চিজ যোগ করতে পারি?"}]},
    {"lang": "Bengali", "turns": [{"intent": "suggest", "query": "চিংড়ি, রসুন এবং মাখন দিয়ে আমি কী তৈরি করতে পারি?"}, {"intent": "modify", "query": "আপনি কি মাখনের পরিবর্তে জলপাই তেল দিতে পারবেন?"}]},

    # Thai
    {"lang": "Thai", "turns": [{"intent": "suggest", "query": "ขอสูตรช็อกโกแลตลาวาเค้กหน่อยได้ไหม?"}, {"intent": "modify", "query": "ทำแบบไม่มีนมและเนยได้ไหม?"}]},
    {"lang": "Thai", "turns": [{"intent": "suggest", "query": "ฉันมีอกไก่ บรอกโคลี และซีอิ๊ว ฉันทำอาหารอะไรได้บ้าง?"}, {"intent": "modify", "query": "ฉันไม่มีบรอกโคลี ใช้ผักโขมแทนได้ไหม?"}]},
    {"lang": "Thai", "turns": [{"intent": "suggest", "query": "ขอสูตรพิซซ่ามาร์เกริต้าแบบคลาสสิกหน่อย"}, {"intent": "modify", "query": "ฉันไม่มีมอสซาเรลล่าชีสสด ใช้อะไรแทนได้บ้าง?"}]},
    {"lang": "Thai", "turns": [{"intent": "suggest", "query": "ขอไอเดียมื้อเย็นสำหรับพาสต้าแบบปราศจากกลูเตนหน่อย"}, {"intent": "modify", "query": "เราใส่พาร์เมซานชีสเพิ่มได้ไหม?"}]},
    {"lang": "Thai", "turns": [{"intent": "suggest", "query": "ฉันมีกุ้ง กระเทียม และเนย ทำอะไรได้บ้าง?"}, {"intent": "modify", "query": "เปลี่ยนจากเนยเป็นน้ำมันมะกอกได้ไหม?"}]},

    # Dutch
    {"lang": "Dutch", "turns": [{"intent": "suggest", "query": "Kun je me een recept geven voor een Chocolate Lava Cake?"}, {"intent": "modify", "query": "Kunnen we het zuivelvrij maken?"}]},
    {"lang": "Dutch", "turns": [{"intent": "suggest", "query": "Ik heb kipfilet, broccoli en sojasaus. Wat kan ik koken?"}, {"intent": "modify", "query": "Ik heb geen broccoli, kan ik in plaats daarvan spinazie gebruiken?"}]},
    {"lang": "Dutch", "turns": [{"intent": "suggest", "query": "Laat me een klassiek recept voor Margherita-pizza zien."}, {"intent": "modify", "query": "Ik heb geen verse mozzarella, wat kan ik gebruiken?"}]},
    {"lang": "Dutch", "turns": [{"intent": "suggest", "query": "Geef me een idee voor een diner met glutenvrije pasta."}, {"intent": "modify", "query": "Kunnen we hier parmezaanse kaas aan toevoegen?"}]},
    {"lang": "Dutch", "turns": [{"intent": "suggest", "query": "Wat kan ik maken met garnalen, knoflook en boter?"}, {"intent": "modify", "query": "Kun je de boter vervangen door olijfolie?"}]},

    # Polish
    {"lang": "Polish", "turns": [{"intent": "suggest", "query": "Czy możesz mi podać przepis na czekoladowe ciasto lawowe?"}, {"intent": "modify", "query": "Czy możemy zrobić to bez nabiału?"}]},
    {"lang": "Polish", "turns": [{"intent": "suggest", "query": "Mam pierś z kurczaka, brokuły i sos sojowy. Co mogę ugotować?"}, {"intent": "modify", "query": "Nie mam brokułów, czy mogę zamiast tego użyć szpinaku?"}]},
    {"lang": "Polish", "turns": [{"intent": "suggest", "query": "Pokaż mi klasyczny przepis na pizzę Margherita."}, {"intent": "modify", "query": "Nie mam świeżej mozzarelli, czego mogę użyć?"}]},
    {"lang": "Polish", "turns": [{"intent": "suggest", "query": "Podaj mi pomysł na obiad z bezglutenowym makaronem."}, {"intent": "modify", "query": "Czy możemy dodać do tego parmezan?"}]},
    {"lang": "Polish", "turns": [{"intent": "suggest", "query": "Co mogę zrobić z krewetek, czosnku i masła?"}, {"intent": "modify", "query": "Czy możesz zamienić masło na oliwę z oliwek?"}]},

    # Greek
    {"lang": "Greek", "turns": [{"intent": "suggest", "query": "Μπορείτε να μου δώσετε μια συνταγή για σουφλέ σοκολάτας;"}, {"intent": "modify", "query": "Μπορούμε να το κάνουμε χωρίς γαλακτοκομικά;"}]},
    {"lang": "Greek", "turns": [{"intent": "suggest", "query": "Έχω στήθος κοτόπουλου, μπρόκολο και σάλτσα σόγιας. Τι μπορώ να μαγειρέψω;"}, {"intent": "modify", "query": "Δεν έχω μπρόκολο, μπορώ να χρησιμοποιήσω σπανάκι στη θέση του;"}]},
    {"lang": "Greek", "turns": [{"intent": "suggest", "query": "Δείξε μου μια κλασική συνταγή για πίτσα Μαργαρίτα."}, {"intent": "modify", "query": "Δεν έχω φρέσκια μοτσαρέλα, τι μπορώ να χρησιμοποιήσω;"}]},
    {"lang": "Greek", "turns": [{"intent": "suggest", "query": "Δώστε μου μια ιδέα για βραδινό με πιάτο ζυμαρικών χωρίς γλουτένη."}, {"intent": "modify", "query": "Μπορούμε να προσθέσουμε τυρί παρμεζάνα σε αυτό;"}]},
    {"lang": "Greek", "turns": [{"intent": "suggest", "query": "Τι μπορώ να φτιάξω με γαρίδες, σκόρδο και βούτυρο;"}, {"intent": "modify", "query": "Μπορείτε να αλλάξετε το βούτυρο με ελαιόλαδο;"}]}
]

# ==========================================
# EVALUATION LOGIC
# ==========================================

def run_graph_and_save(writer, row_id, lang, query, expected_intent, config, is_multi_turn=False, turn_num=1):
    inputs = {"messages": [HumanMessage(content=query)]}
    
    start_time = time.perf_counter()
    last_node_time = start_time
    
    extracted_mode = None
    extracted_search = None
    extracted_diet = None
    extracted_beverage = None
    final_response = ""
    
    # New tracking variables
    node_latencies = {}
    modified_ingredients = []
    
    try:
        for output in app.stream(inputs, config=config):
            current_time = time.perf_counter()
            
            for key, value in output.items():
                # 1. Track Node Latency (key is the node name!)
                node_latencies[key] = round(current_time - last_node_time, 2)
                
                # 2. Extract State Variables
                if "mode" in value:
                    extracted_mode = value.get("mode")
                if "search_query" in value:
                    extracted_search = value.get("search_query")
                if "diet" in value:
                    extracted_diet = value.get("diet")
                if "beverage" in value:
                    extracted_beverage = value.get("beverage")
                    
                # 3. Grab the recipe ingredients AFTER the modification node runs!
                if key == "modify_recipe_node" and "current_recipe_ingredients" in value:
                    modified_ingredients = value["current_recipe_ingredients"]
                    
                if "messages" in value and len(value["messages"]) > 0:
                    final_response = value["messages"][-1].content
                    
            last_node_time = time.perf_counter() # Reset timer for the next node
            
    except Exception as e:
        final_response = f"ERROR: {str(e)}"
        
    latency = round(time.perf_counter() - start_time, 2)
    response_lang_check = "Generated" if len(final_response) > 10 else "Empty/Error"

    row_data = {
        "lang": lang, 
        "query": query, 
        "expected_intent": expected_intent,
        "extracted_mode": extracted_mode, 
        "extracted_search": extracted_search,
        "extracted_diet": extracted_diet,
        "extracted_beverage": extracted_beverage,
        "latency_sec": latency, 
        "node_latencies": json.dumps(node_latencies),
        "modified_ingredients": json.dumps(modified_ingredients) if modified_ingredients else "",
        "response_language": response_lang_check, 
        "final_response_text": final_response
    }
    
    if is_multi_turn:
        row_data["session_id"] = row_id
        row_data["turn"] = turn_num
    else:
        row_data["id"] = row_id

    writer.writerow(row_data)

def evaluate_single_turn():
    print("\n🚀 Starting SINGLE-TURN Evaluation...")
    with open(SINGLE_RESULTS_PATH, "w", encoding="utf-8", newline="") as outfile:
        fieldnames = ["id", "lang", "query", "expected_intent", "extracted_mode", "extracted_search", "extracted_diet", "extracted_beverage", "latency_sec", "node_latencies", "modified_ingredients", "response_language", "final_response_text"]
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for idx, row in enumerate(SINGLE_TURN_DATASET):
            row_id = idx + 1
            print(f"[{row_id}/{len(SINGLE_TURN_DATASET)}] Single-Turn: {row['lang']}...")
            config = {"configurable": {"thread_id": f"single_turn_final_{row_id}"}}
            run_graph_and_save(writer, row_id, row['lang'], row['query'], row['intent'], config)

def evaluate_multi_turn():
    print("\n🚀 Starting MULTI-TURN Evaluation...")
    with open(MULTI_RESULTS_PATH, "w", encoding="utf-8", newline="") as outfile:
        fieldnames = ["session_id", "turn", "lang", "query", "expected_intent", "extracted_mode", "extracted_search", "extracted_diet", "extracted_beverage", "latency_sec", "node_latencies", "modified_ingredients", "response_language", "final_response_text"]
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for session_id, session in enumerate(MULTI_TURN_SESSIONS):
            sid = session_id + 1
            print(f"\n--- Session {sid}/100 ({session['lang']}) ---")
            config = {"configurable": {"thread_id": f"multi_turn_session_final_{sid}"}} 
            
            for turn_idx, turn in enumerate(session["turns"]):
                t_num = turn_idx + 1
                print(f"  -> Turn {t_num}: {turn['intent']}...")
                run_graph_and_save(writer, sid, session['lang'], turn['query'], turn['intent'], config, is_multi_turn=True, turn_num=t_num)

if __name__ == "__main__":
    evaluate_single_turn()
    evaluate_multi_turn()
    print(f"\n✅ All evaluations complete. Check '{SINGLE_RESULTS_PATH}' and '{MULTI_RESULTS_PATH}'.")