from pydantic import BaseModel,Field
from typing import Optional 

class Student(BaseModel):
    name:str = 'nikhil'
    age:Optional[int]=None 
    #email:EmailStr
    cgpa:float=Field(gt=0,lt=10,default=5,description='A decimal value represeting the cgpa of student')



new_student = {'age':'25','cgpa':5}
student = Student(**new_student)
print(student.json())

