from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session

from database import SessionLocal, engine
import models
import schemas
import crud

models.Base.metadata.create_all(bind=engine)

app = FastAPI()


def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()


@app.get("/")
def home():

    return {
        "message": "Todo API is Running"
    }


@app.get(
    "/todos",
    response_model=list[schemas.TodoResponse]
)
def get_todos(
    db: Session = Depends(get_db)
):

    return crud.get_all_todos(db)


@app.get(
    "/todos/{todo_id}",
    response_model=schemas.TodoResponse
)
def get_todo(
    todo_id: int,
    db: Session = Depends(get_db)
):

    todo = crud.get_todo(db, todo_id)

    if todo is None:

        raise HTTPException(
            status_code=404,
            detail="Todo not found"
        )

    return todo


@app.post(
    "/todos",
    response_model=schemas.TodoResponse
)
def create_todo(
    todo: schemas.TodoCreate,
    db: Session = Depends(get_db)
):

    return crud.create_todo(db, todo)


@app.put(
    "/todos/{todo_id}",
    response_model=schemas.TodoResponse
)
def update_todo(
    todo_id: int,
    todo: schemas.TodoUpdate,
    db: Session = Depends(get_db)
):

    updated = crud.update_todo(
        db,
        todo_id,
        todo
    )

    if updated is None:

        raise HTTPException(
            status_code=404,
            detail="Todo not found"
        )

    return updated


@app.delete("/todos/{todo_id}")
def delete_todo(
    todo_id: int,
    db: Session = Depends(get_db)
):

    deleted = crud.delete_todo(db, todo_id)

    if deleted is None:

        raise HTTPException(
            status_code=404,
            detail="Todo not found"
        )

    return {
        "message": "Todo deleted successfully"
    }