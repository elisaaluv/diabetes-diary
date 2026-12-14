import os
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import bcrypt
import jwt
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from psycopg.rows import dict_row
from pydantic import BaseModel


# --- 1. Приложение, CORS, безопасность и подключение к БД ---

app = FastAPI(title="Diabetes Diary API")

raw_origins = os.getenv("CORS_ORIGINS", "").strip()
allowed_origins = (
    [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
    if raw_origins
    else ["*"]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATABASE_URL = os.getenv("DATABASE_URL")

DB_CONFIG = {
    "host": os.getenv("PGHOST", "localhost"),
    "port": int(os.getenv("PGPORT", "5432")),
    "dbname": os.getenv("PGDATABASE", "diabetes_coursework"),
    "user": os.getenv("PGUSER", "postgres"),
    "password": os.getenv("PGPASSWORD", ""),
}

JWT_SECRET = os.getenv("JWT_SECRET")
if not JWT_SECRET:
    raise RuntimeError("Не задана переменная окружения JWT_SECRET")

JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 72


def get_conn():
    if DATABASE_URL:
        return psycopg.connect(DATABASE_URL, row_factory=dict_row)
    return psycopg.connect(**DB_CONFIG, row_factory=dict_row)


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    if not password_hash:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(user_id: int) -> str:
    payload = {
        "sub": str(user_id),
        "exp": datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRE_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Требуется авторизация")

    token = authorization.removeprefix("Bearer ").strip()
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise HTTPException(status_code=401, detail="Недействительный или истёкший токен")

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT user_id, full_name, email, birth_date, carb_per_xe_g, insulin_per_xe
                    FROM app_user
                    WHERE user_id = %s;
                    """,
                    (user_id,),
                )
                user = cur.fetchone()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка чтения пользователя: {e}")

    if not user:
        raise HTTPException(status_code=401, detail="Пользователь не найден")
    return user


def _resolve_timezone(tz: str | None) -> ZoneInfo | timezone | None:
    if not tz:
        return None
    try:
        return ZoneInfo(tz.strip())
    except ZoneInfoNotFoundError:
        raise HTTPException(
            status_code=400,
            detail=f"Некорректный часовой пояс: {tz}",
        )


def _matches_target_day(dt_val, target_day: date, target_tz: ZoneInfo | timezone | None) -> bool:
    if dt_val is None:
        return False

    if isinstance(dt_val, datetime):
        dt = dt_val
        if target_tz is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=target_tz)
            else:
                dt = dt.astimezone(target_tz)
        return dt.date() == target_day

    if isinstance(dt_val, date):
        return dt_val == target_day

    return str(dt_val).startswith(target_day.isoformat())


def _normalize_event_dt(dt_val: datetime | None, tz_name: str | None = None) -> datetime:
    if dt_val is None:
        target_tz = _resolve_timezone(tz_name)
        now_dt = datetime.now(target_tz) if target_tz else datetime.now()
        return now_dt.replace(tzinfo=None)

    if dt_val.tzinfo is not None:
        target_tz = _resolve_timezone(tz_name)
        if target_tz is not None:
            return dt_val.astimezone(target_tz).replace(tzinfo=None)
        return dt_val.astimezone(timezone.utc).replace(tzinfo=None)

    return dt_val


# --- 2. Pydantic-модели ---

class RegisterRequest(BaseModel):
    full_name: str
    email: str
    password: str
    birth_date: date | None = None
    carb_per_xe_g: float = 12.0
    insulin_per_xe: float = 1.5


class LoginRequest(BaseModel):
    email: str
    password: str


class UserCoefficientsUpdate(BaseModel):
    carb_per_xe_g: float
    insulin_per_xe: float


class FoodCreate(BaseModel):
    name: str
    category: str | None = None
    carbs_per_100g: float


class MealFoodItem(BaseModel):
    food_id: int
    amount_g: float


class DiaryEntryCreate(BaseModel):
    meal_type: str = "Завтрак"
    eaten_at: datetime | None = None
    tz: str | None = None
    items: list[MealFoodItem] = []
    glucose_mmol: float | None = None
    medication_id: int | None = None
    dose: float | None = None
    note_text: str | None = None


# --- 3. Авторизация и профиль ---

@app.post("/auth/register")
def register(data: RegisterRequest):
    email_clean = data.email.strip().lower()
    if not data.full_name.strip() or not email_clean or len(data.password) < 4:
        raise HTTPException(
            status_code=400,
            detail="Укажите имя, email и пароль (минимум 4 символа)",
        )

    pw_hash = hash_password(data.password)
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO app_user (
                        full_name, email, password_hash, birth_date, carb_per_xe_g, insulin_per_xe
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING user_id, full_name, email, birth_date, carb_per_xe_g, insulin_per_xe;
                    """,
                    (
                        data.full_name.strip(),
                        email_clean,
                        pw_hash,
                        data.birth_date,
                        data.carb_per_xe_g,
                        data.insulin_per_xe,
                    ),
                )
                user = cur.fetchone()
            conn.commit()
    except psycopg.errors.UniqueViolation:
        raise HTTPException(status_code=400, detail="Пользователь с таким email уже существует")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка регистрации: {e}")

    token = create_access_token(user["user_id"])
    return {"access_token": token, "token_type": "bearer", "user": user}


@app.post("/auth/login")
def login(data: LoginRequest):
    email_clean = data.email.strip().lower()
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT user_id, full_name, email, password_hash, birth_date, carb_per_xe_g, insulin_per_xe
                    FROM app_user
                    WHERE LOWER(email) = %s;
                    """,
                    (email_clean,),
                )
                row = cur.fetchone()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка входа: {e}")

    if not row or not verify_password(data.password, row.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Неверный email или пароль")

    user = {
        "user_id": row["user_id"],
        "full_name": row["full_name"],
        "email": row["email"],
        "birth_date": row["birth_date"],
        "carb_per_xe_g": row["carb_per_xe_g"],
        "insulin_per_xe": row["insulin_per_xe"],
    }
    token = create_access_token(user["user_id"])
    return {"access_token": token, "token_type": "bearer", "user": user}


@app.get("/auth/me")
def get_me(current_user=Depends(get_current_user)):
    return current_user


@app.patch("/users/me/coefficients")
def update_my_coefficients(
    coeffs: UserCoefficientsUpdate,
    current_user=Depends(get_current_user),
):
    if coeffs.carb_per_xe_g <= 0 or coeffs.insulin_per_xe <= 0:
        raise HTTPException(
            status_code=400,
            detail="Коэффициенты должны быть больше нуля",
        )

    user_id = current_user["user_id"]
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE app_user
                    SET carb_per_xe_g = %s, insulin_per_xe = %s
                    WHERE user_id = %s
                    RETURNING user_id, full_name, email, carb_per_xe_g, insulin_per_xe;
                    """,
                    (coeffs.carb_per_xe_g, coeffs.insulin_per_xe, user_id),
                )
                updated = cur.fetchone()
            conn.commit()
        return updated
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка обновления коэффициентов: {e}")


# --- 4. Справочники и дневник ---

@app.get("/health")
def health():
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 AS ok;")
                row = cur.fetchone()
        return {"status": "ok", "db": row["ok"] == 1}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка подключения к БД: {e}")


@app.get("/foods")
def get_foods(_user=Depends(get_current_user)):
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT food_id, name, category, carbs_per_100g
                    FROM food_item
                    ORDER BY category, name;
                    """
                )
                return cur.fetchall()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка запроса продуктов: {e}")


@app.post("/foods")
def create_food(food: FoodCreate, _user=Depends(get_current_user)):
    name_clean = food.name.strip()
    if not name_clean:
        raise HTTPException(status_code=400, detail="Укажите название продукта")
    if food.carbs_per_100g < 0:
        raise HTTPException(status_code=400, detail="Углеводы на 100 г не могут быть отрицательными")

    category_clean = food.category.strip() if food.category and food.category.strip() else None
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO food_item (name, category, carbs_per_100g)
                    VALUES (%s, %s, %s)
                    RETURNING food_id, name, category, carbs_per_100g;
                    """,
                    (name_clean, category_clean, food.carbs_per_100g),
                )
                created = cur.fetchone()
            conn.commit()
        return created
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка добавления продукта: {e}")


@app.get("/medications")
def get_medications(_user=Depends(get_current_user)):
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT medication_id, name, med_type, unit
                    FROM medication
                    ORDER BY name;
                    """
                )
                return cur.fetchall()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка чтения лекарств: {e}")


@app.get("/diary")
def get_diary(
    day: date | None = None,
    tz: str | None = None,
    current_user=Depends(get_current_user),
):
    user_id = current_user["user_id"]
    target_tz = _resolve_timezone(tz)

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT *
                    FROM diary_view
                    WHERE user_id = %s
                    ORDER BY eaten_at DESC;
                    """,
                    (user_id,),
                )
                rows = cur.fetchall()

        if day is not None:
            filtered = []
            for row in rows:
                dt_val = row.get("eaten_at") or row.get("event_time") or row.get("Дата")
                if _matches_target_day(dt_val, day, target_tz):
                    filtered.append(row)
            return filtered

        return rows
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка чтения дневника: {e}")


@app.get("/meals-summary")
def get_meals_summary(current_user=Depends(get_current_user)):
    user_id = current_user["user_id"]
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT *
                    FROM meal_summary
                    WHERE user_id = %s
                    ORDER BY eaten_at DESC;
                    """,
                    (user_id,),
                )
                return cur.fetchall()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка расчёта приёмов пищи: {e}")


@app.get("/daily-summary")
def get_daily_summary(current_user=Depends(get_current_user)):
    user_id = current_user["user_id"]
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT *
                    FROM daily_summary
                    WHERE user_id = %s
                    ORDER BY day DESC;
                    """,
                    (user_id,),
                )
                return cur.fetchall()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка дневной сводки: {e}")


@app.post("/diary-entry")
def create_diary_entry(entry: DiaryEntryCreate, current_user=Depends(get_current_user)):
    user_id = current_user["user_id"]
    event_dt = _normalize_event_dt(entry.eaten_at, entry.tz)

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                meal_id = None
                created_meal = None

                if entry.items:
                    cur.execute(
                        """
                        INSERT INTO meal (user_id, eaten_at, meal_type)
                        VALUES (%s, %s, %s)
                        RETURNING meal_id, user_id, eaten_at, meal_type;
                        """,
                        (user_id, event_dt, entry.meal_type),
                    )
                    created_meal = cur.fetchone()
                    meal_id = created_meal["meal_id"]

                    for item in entry.items:
                        cur.execute(
                            """
                            INSERT INTO meal_item (meal_id, food_id, amount_g)
                            VALUES (%s, %s, %s);
                            """,
                            (meal_id, item.food_id, item.amount_g),
                        )

                created_glucose = None
                if entry.glucose_mmol is not None:
                    cur.execute(
                        """
                        INSERT INTO glucose_measurement (user_id, meal_id, measured_at, value_mmol)
                        VALUES (%s, %s, %s, %s)
                        RETURNING measurement_id, user_id, meal_id, measured_at, value_mmol;
                        """,
                        (user_id, meal_id, event_dt, entry.glucose_mmol),
                    )
                    created_glucose = cur.fetchone()

                created_intake = None
                if entry.medication_id is not None and entry.dose is not None:
                    cur.execute(
                        """
                        INSERT INTO medication_intake (user_id, medication_id, meal_id, taken_at, dose)
                        VALUES (%s, %s, %s, %s, %s)
                        RETURNING intake_id, user_id, medication_id, meal_id, taken_at, dose;
                        """,
                        (user_id, entry.medication_id, meal_id, event_dt, entry.dose),
                    )
                    created_intake = cur.fetchone()

                created_note = None
                if entry.note_text and entry.note_text.strip():
                    clean_note = entry.note_text.strip()
                    cur.execute(
                        """
                        SELECT note_id
                        FROM note
                        WHERE user_id = %s AND created_at = %s
                        ORDER BY note_id DESC
                        LIMIT 1;
                        """,
                        (user_id, event_dt),
                    )
                    existing_note = cur.fetchone()
                    if existing_note:
                        cur.execute(
                            """
                            UPDATE note
                            SET text = %s
                            WHERE note_id = %s
                            RETURNING note_id, user_id, created_at, text;
                            """,
                            (clean_note, existing_note["note_id"]),
                        )
                    else:
                        cur.execute(
                            """
                            INSERT INTO note (user_id, created_at, text)
                            VALUES (%s, %s, %s)
                            RETURNING note_id, user_id, created_at, text;
                            """,
                            (user_id, event_dt, clean_note),
                        )
                    created_note = cur.fetchone()

            conn.commit()

        return {
            "meal": created_meal,
            "glucose": created_glucose,
            "medication_intake": created_intake,
            "note": created_note,
        }
    except psycopg.errors.ForeignKeyViolation:
        raise HTTPException(
            status_code=400,
            detail="Неверный food_id или medication_id",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка сохранения записи: {e}")