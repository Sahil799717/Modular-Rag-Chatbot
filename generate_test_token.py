
from app.core.security import create_access_token

token = create_access_token("test-user-001")

print(token)
