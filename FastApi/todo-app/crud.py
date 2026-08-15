from sqlalchemy.orm import Session

import models
import schemas


def get_all_todos(db: Session):
    return db.query(models.Todo).all()


def get_todo(db: Session, todo_id: int):
    return (
        db.query(models.Todo)
        .filter(models.Todo.id == todo_id)
        .first()
    )


def create_todo(db: Session, todo: schemas.TodoCreate):

    new_todo = models.Todo(
        title=todo.title
    )

    db.add(new_todo)

    db.commit()

    db.refresh(new_todo)

    return new_todo


def update_todo(
    db: Session,
    todo_id: int,
    todo: schemas.TodoUpdate,
):

    existing = get_todo(db, todo_id)

    if existing is None:
        return None

    existing.title = todo.title
    existing.completed = todo.completed

    db.commit()

    db.refresh(existing)

    return existing


def delete_todo(db: Session, todo_id: int):

    todo = get_todo(db, todo_id)

    if todo is None:
        return None

    db.delete(todo)

    db.commit()

    return todo