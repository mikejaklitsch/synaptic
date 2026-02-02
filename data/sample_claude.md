# Sample Project

This is a sample claude.md file for testing the neural knowledge graph.

## Architecture

The application follows a layered architecture:
- **Presentation Layer**: React frontend with TypeScript
- **API Layer**: FastAPI backend with Python
- **Data Layer**: PostgreSQL database with Redis caching

## Authentication

We use JWT tokens for authentication:
- Access tokens expire after 15 minutes
- Refresh tokens expire after 7 days
- Tokens are stored in httpOnly cookies

The auth flow uses OAuth2 with support for:
- Google login
- GitHub login
- Email/password

## API Conventions

All API endpoints follow these conventions:
- REST naming: `/api/v1/resources`
- JSON responses with `data`, `error`, `meta` fields
- Standard HTTP status codes
- Rate limiting: 100 requests per minute

## Database

PostgreSQL is the primary database:
- Migrations managed with Alembic
- Connection pooling with `asyncpg`
- Read replicas for heavy queries

Redis is used for:
- Session storage
- Rate limiting
- Caching hot data

## Testing

We use pytest for testing:
- Unit tests in `tests/unit/`
- Integration tests in `tests/integration/`
- E2E tests with Playwright in `tests/e2e/`

Coverage target: 80%

## Deployment

Deployed on AWS:
- ECS Fargate for containers
- RDS for PostgreSQL
- ElastiCache for Redis
- CloudFront for CDN

CI/CD via GitHub Actions.
