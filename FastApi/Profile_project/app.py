# from fastapi import FastAPI, Form, Request
# from fastapi.staticfiles import StaticFiles
# from fastapi.templating import Jinja2Templates

# app = FastAPI()

# # Static Folder
# app.mount("/static", StaticFiles(directory="static"), name="static")

# # Template Folder
# templates = Jinja2Templates(directory="templates")


# @app.get("/")
# def home(request: Request):
#     return templates.TemplateResponse(
#         request=request,
#         name="form.html"
#     )


# @app.post("/submit")
# def submit(
#     request: Request,
#     name: str = Form(...),
#     age: int = Form(...),
#     email: str = Form(...),
#     phone: str = Form(...),
#     city: str = Form(...),
#     skills: str = Form(...)
# ):

#     return templates.TemplateResponse(
#         request=request,
#         name="result.html",
#         context={
#             "name": name,
#             "age": age,
#             "email": email,
#             "phone": phone,
#             "city": city,
#             "skills": skills
#         }
#     )


# app.py
from fastapi import FastAPI, Form, Request, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from models import User, SessionLocal

app = FastAPI()

# Static Folder
app.mount("/static", StaticFiles(directory="static"), name="static")

# Template Folder
templates = Jinja2Templates(directory="templates")

# Dependency: get DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="form.html"
    )

@app.post("/submit")
def submit(
    request: Request,
    name: str = Form(...),
    age: int = Form(...),
    email: str = Form(...),
    phone: str = Form(...),
    city: str = Form(...),
    skills: str = Form(...),
    db: Session = Depends(get_db)
):
    # Save to SQLite
    user = User(
        name=name,
        age=age,
        email=email,
        phone=phone,
        city=city,
        skills=skills
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "name": name,
            "age": age,
            "email": email,
            "phone": phone,
            "city": city,
            "skills": skills
        }
    )

@app.get("/users")
def get_users(db: Session = Depends(get_db)):
    return db.query(User).all()


@app.get("/edit/{user_id}")
def edit_user(user_id: int, request: Request, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == user_id).first()
    return templates.TemplateResponse(
        request=request,
        name="edit.html",
        context={
            "user": user
        }
    )

@app.post("/update/{user_id}")
def update_user(
    user_id: int,
    request: Request,
    name: str = Form(...),
    age: int = Form(...),
    email: str = Form(...),
    phone: str = Form(...),
    city: str = Form(...),
    skills: str = Form(...),
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(User.id == user_id).first()
    user.name = name
    user.age = age
    user.email = email
    user.phone = phone
    user.city = city
    user.skills = skills
    db.commit()
    return templates.TemplateResponse(
    request=request,
    name="result.html",
    context={
        "name": name,
        "age": age,
        "email": email,
        "phone": phone,
        "city": city,
        "skills": skills,
    },
)
@app.get("/delete/{user_id}")
def delete_user(user_id: int, request: Request, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == user_id).first()
    db.delete(user)
    db.commit()
    users = db.query(User).all()
    return templates.TemplateResponse(
    request=request,
    name="users.html",
    context={
        "users": users
    }
)

@app.get("/users/html")
def show_users(request: Request, db: Session = Depends(get_db)):
    users = db.query(User).all()
    return templates.TemplateResponse(
    request=request,
    name="users.html",
    context={
        "users": users
    }
)
