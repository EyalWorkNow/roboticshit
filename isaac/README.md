# USK × NVIDIA Isaac Lab — חבילת פורט (שלב 1)

## מה זה
אותה שכבת-USK שמוכחת ב-MuJoCo — מדיניות ההליכה העטופה (motion.pt,
‏LSTM של Unitree) תחת ה-Navigator הדטרמיניסטי — רצה בתוך
**NVIDIA Isaac Lab (PhysX)**. ‏motion.pt אומן במקור ב-Isaac Gym, כך
שהפוליסה "חוזרת הביתה"; מה שנבחן חוצה-מנוע הוא העטיפה של USK:
משילות פקודות, ניווט-נקודות, פסקי-דין בשערים, ומצב העמידה-השקטה
(הקפאת שעון-הפאזה).

## דרישות (המכונה המריצה — לא המק הזה)
- לינוקס (Ubuntu 22.04) או Windows, עם **NVIDIA RTX GPU** (Isaac לא רץ על Apple Silicon — לכן החבילה נכתבה כאן אך מורצת שם)
- Isaac Sim 4.2+ ו-Isaac Lab 2.x מותקנים ([מדריך רשמי](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html))
- אפשרות ענן: AWS g5/g6 או Omniverse cloud

## הרצה — שתי דרכים

### דרך א': ענן בלחיצה (סקריפטים מוכנים)
```bash
# על המק (דורש: brew install awscli && aws configure):
cd isaac && bash cloud_launch.sh
# ואז להדביק את 3 הפקודות שהוא מדפיס (scp → setup → run)
# עלות: ~$1/שעה (g6.xlarge). לא לשכוח terminate בסוף!
```

### דרך ב': מכונת NVIDIA קיימת
```bash
# 1) העתיקו את התיקייה isaac/ למכונת ה-NVIDIA, ולצידה את המשקולות:
cp <repo>/external/unitree_rl_gym/deploy/pre_train/g1/motion.pt isaac/

# 2) מתוך שורש Isaac Lab:
./isaaclab.sh -p /path/to/isaac/usk_isaac_bridge.py --headless
#   (בלי --headless לקבלת חלון תלת-ממד)
```

## השערים (מודפסים בסוף הריצה)
| שער | קריטריון |
|---|---|
| I-W1 | עמידה 3 שניות, root z > 0.55 |
| I-W2 | הליכה ≥ 2.0 מ' ב-8 שניות, זקוף |
| I-W3 | סיור 3 נקודות-דרך, כל אחת בתוך 0.35 מ' |
| I-W4 | עצירה נקייה: עמידה-שקטה בהקפאת-פאזה, מסלול-רגל < 5 ס"מ ב-3 שניות |

## כותרת-יושר
- הקובץ נכתב על מק (Apple M1) שבו Isaac לא מסוגל לרוץ — **לא נבדק ע"י
  המחבר**; צפו לחיכוך-API בהרצה ראשונה. המבנה משקף אחד-לאחד את
  `mujoco/usk_g1_walk.py` המוכח.
- מיפוי המפרקים נעשה **לפי שם** (Isaac מסדר מפרקים breadth-first —
  אסור להניח את סדר ה-MJCF).
- ה-PD המובנה של הרגליים מאופס כדי שהעטיפה תהיה בקר-הרגליים היחיד
  (לקח סרוו-מפעל-מול-מומנט מ-MuJoCo).
- **שלב 2 מוצהר ולא נטען**: הרכבת יד-Shadow ב-USD + פורט חבילת
  המניפולציה (אחיזה/נשיאה/קופסה/קרטון) — דורש עבודת ריגינג ב-USD.
