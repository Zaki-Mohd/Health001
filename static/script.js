
document.addEventListener('DOMContentLoaded', () => {

    // GSAP Animations
    gsap.from('header h1', { duration: 1, y: -50, opacity: 0, ease: 'bounce' });
    gsap.from('header p', { duration: 1, y: -30, opacity: 0, delay: 0.5, ease: 'power3.out' });
    gsap.from('.form-container', { duration: 1, scale: 0.9, opacity: 0, delay: 0.8, ease: 'elastic.out(1, 0.75)' });

    const predictionForm = document.getElementById('prediction-form');
    const resultsContainer = document.getElementById('results-container');

    predictionForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const formData = {
            avg_heart_rate: parseFloat(document.getElementById('avg_heart_rate').value),
            duration_minutes: parseFloat(document.getElementById('duration_minutes').value),
            distance_km: parseFloat(document.getElementById('distance_km').value),
            intensity: document.getElementById('intensity').value,
            activity_type: document.getElementById('activity_type').value,
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(formData),
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const result = await response.json();

            // Display results with animation
            displayResults(result);

        } catch (error) {
            console.error('Prediction Error:', error);
            alert('An error occurred. Please check the console for more details.');
        }
    });

    function displayResults(result) {
        if (resultsContainer.style.display === 'none') {
            resultsContainer.style.display = 'block';
            gsap.from('.results-container', { duration: 1, y: 50, opacity: 0, ease: 'power3.out' });
        }

        // Update each result field with a staggered animation
        const resultItems = gsap.utils.toArray('.result-item p');
        gsap.fromTo(resultItems, 
            { opacity: 0, y: 20 }, 
            { 
                opacity: 1, 
                y: 0, 
                duration: 0.5, 
                stagger: 0.1, 
                ease: 'power2.out' 
            }
        );

        document.getElementById('predicted_calories').textContent = result.predicted_calories;
        document.getElementById('avg_speed_kmh').textContent = `${result.avg_speed_kmh} km/h`;
        document.getElementById('hr_zone').textContent = result.hr_zone;
        document.getElementById('overload').textContent = result.overload;
        document.getElementById('hr_anomaly').textContent = result.hr_anomaly;
        document.getElementById('fitness_score').textContent = result.fitness_score;
        document.getElementById('fitness_status').textContent = result.fitness_status;
    }
});
