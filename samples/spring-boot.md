# Spring Boot notes

## Configuration
Spring Boot reads application.yml, then profile files like application-prod.yml, and environment variables override both.
Use @ConfigurationProperties with a record to bind a typed block of settings.

## Testing
A test resource named application.yml shadows the main one completely. Name it application-test.yml and activate it
with @ActiveProfiles("test") instead.
@SpringBootTest starts the full context; @WebMvcTest starts only the web layer.

## Resilience
Resilience4j provides circuit breakers, retries and time limiters. A circuit breaker opens after the failure rate
crosses a threshold and short-circuits calls to a fallback until the wait duration passes.
