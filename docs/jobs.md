# Job retries
The scheduler retries failed jobs with exponential backoff. Each retry doubles the delay up to five minutes. When the attempt limit is reached, the delivery moves to the dead-letter queue. Workers claim deliveries using a lease. An expired lease allows another worker to claim the delivery.
