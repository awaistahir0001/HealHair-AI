// main.js
// handles the form submit, recommendations, and Google Maps with nearby dermatologists

const form = document.getElementById("upload-form");
const imageInput = document.getElementById("image-input");
const previewImg = document.getElementById("preview-img");
const resultDiv = document.getElementById("result");

const recommendBtn = document.getElementById("recommend-btn");
const descBox = document.getElementById("user-description");
const recDiv = document.getElementById("recommendation-result");

const mapSection = document.getElementById("map-section");
const showMapBtn = document.getElementById("show-map-btn");

let map = null;
let placesService = null;
let userMarker = null;
let markers = [];

// ===================== Image preview =====================
imageInput.addEventListener("change", function () {
    const file = this.files[0];
    if (!file) {
        previewImg.style.display = "none";
        return;
    }
    const reader = new FileReader();
    reader.onload = function (e) {
        previewImg.src = e.target.result;
        previewImg.style.display = "block";
    };
    reader.readAsDataURL(file);
});
// ===================== Prediction =====================
form.addEventListener("submit", async function (e) {
    e.preventDefault();
    resultDiv.innerHTML = "Analyzing...";

    const file = imageInput.files[0];
    if (!file) {
        resultDiv.innerHTML = "Please select an image first.";
        return;
    }

    const formData = new FormData();
    formData.append("image", file);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            const err = await response.json();
            resultDiv.innerHTML = "Error: " + (err.error || "Something went wrong");
            return;
        }

        const data = await response.json();

        // ---------- Simple, user-friendly summary ----------
        const cls = data.predicted_class_name;
        const confPct = (data.confidence * 100).toFixed(2);

        window.lastPrediction = data;

        let title, message, toneClass;
        if (cls.toLowerCase() === "normal") {
            title = "No obvious signs of folliculitis detected.";
            message =
                "Your scalp appears normal based on this image. If you still feel discomfort, you can describe your symptoms below or consult a dermatologist.";
            toneClass = "prediction-normal";
        } else {
            title = "Possible folliculitis detected.";
            message =
                "This image shows features that look like folliculitis. You can describe your symptoms below so we can suggest next steps.";
            toneClass = "prediction-alert";
        }

        const html = `
            <div class="prediction-summary ${toneClass}">
                <h3>${title}</h3>
                <p>${message}</p>
                <div class="prediction-badges">
                    <span class="pill pill-label">Predicted: <strong>${cls}</strong></span>
                    <span class="pill pill-confidence">Confidence: <strong>${confPct}%</strong></span>
                </div>
                <p class="prediction-note">
                    This is an AI-based screening, not a medical diagnosis. Always consult a dermatologist for medical decisions.
                </p>
            </div>
        `;

        resultDiv.innerHTML = html;

        // Show / hide description + map section based on diagnosis
        // Show / hide description + map section based on diagnosis
        const descSection = document.getElementById("description-section");

        // If not normal → ask for symptoms, and show map later after recommendations
        if (cls.toLowerCase() !== "normal") {
            descSection.style.display = "block";
            mapSection.style.display = "none";
            recDiv.innerHTML = "";
        } else {
            // If normal → no symptom box, but user can still view nearby dermatologists
            descSection.style.display = "none";
            mapSection.style.display = "block";
            recDiv.innerHTML = "";
        }


    } catch (error) {
        console.error(error);
        resultDiv.innerHTML = "Error: could not connect to server.";
    }
});


// ===================== Recommendations =====================
recommendBtn.addEventListener("click", async function () {
    if (!window.lastPrediction) {
        recDiv.innerHTML = "Please run a prediction first.";
        return;
    }

    recDiv.innerHTML = "Generating recommendations...";

    const description = descBox.value;

    const response = await fetch("/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            diagnosis: window.lastPrediction.predicted_class_name,
            description: description
        })
    });

    const data = await response.json();

    recDiv.innerHTML = `
        <h3>Recommendations</h3>
        <p style="white-space: pre-line;">${data.recommendation}</p>
    `;

    // After recommendations, show map section
    mapSection.style.display = "block";
});

// ===================== Google Maps & Places =====================
showMapBtn.addEventListener("click", function () {
    if (!navigator.geolocation) {
        alert("Geolocation is not supported by your browser.");
        return;
    }

    showMapBtn.disabled = true;
    showMapBtn.textContent = "Locating...";

    navigator.geolocation.getCurrentPosition(
        position => {
            const lat = position.coords.latitude;
            const lng = position.coords.longitude;
            initMapAndSearch(lat, lng);
        },
        error => {
            console.error(error);
            alert("Could not get your location. Please allow location access.");
            showMapBtn.disabled = false;
            showMapBtn.textContent = "Show nearby dermatologists";
        }
    );
});

function initMapAndSearch(lat, lng) {
    const userLocation = { lat: lat, lng: lng };

    if (!map) {
        map = new google.maps.Map(document.getElementById("map"), {
            center: userLocation,
            zoom: 14
        });
        placesService = new google.maps.places.PlacesService(map);
    } else {
        map.setCenter(userLocation);
    }

    // Clear old markers
    markers.forEach(m => m.setMap(null));
    markers = [];

    // User marker
    if (userMarker) {
        userMarker.setMap(null);
    }
    userMarker = new google.maps.Marker({
        position: userLocation,
        map: map,
        title: "Your location",
        icon: {
            path: google.maps.SymbolPath.CIRCLE,
            scale: 6
        }
    });

    // Nearby search for dermatologists
    const request = {
        location: userLocation,
        radius: 3000, // meters
        keyword: "dermatologist",
        type: "doctor"
    };

    placesService.nearbySearch(request, handlePlacesResult);
}

function handlePlacesResult(results, status) {
    showMapBtn.disabled = false;
    showMapBtn.textContent = "Show nearby dermatologists";

    const listEl = document.getElementById("places-list");
    listEl.innerHTML = "";

    if (status !== google.maps.places.PlacesServiceStatus.OK || !results) {
        listEl.innerHTML = "<p>No nearby dermatologists found.</p>";
        return;
    }

    results.forEach(place => {
        if (!place.geometry || !place.geometry.location) return;

        // Marker on the map
        const marker = new google.maps.Marker({
            map: map,
            position: place.geometry.location,
            title: place.name
        });
        markers.push(marker);

        // Request extra details: rating, phone, maps URL, etc.
        const detailsRequest = {
            placeId: place.place_id,
            fields: [
                "name",
                "rating",
                "user_ratings_total",
                "formatted_phone_number",
                "vicinity",
                "url"
            ]
        };

        placesService.getDetails(detailsRequest, (details, detStatus) => {
            // fallbacks if details call fails
            const name = (details && details.name) || place.name || "Unknown clinic";
            const vicinity =
                (details && details.vicinity) ||
                place.vicinity ||
                "Address unavailable";
            const rating = details && details.rating;
            const totalReviews = details && details.user_ratings_total;
            const phone = details && details.formatted_phone_number;
            const mapsUrl =
                (details && details.url) ||
                `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(
                    name + " " + vicinity
                )}`;

            // Build rating HTML (stars + text)
            let ratingHtml = "";
            if (typeof rating === "number") {
                const rounded = Math.round(rating);
                const stars =
                    "★".repeat(rounded) + "☆".repeat(Math.max(0, 5 - rounded));
                ratingHtml = `
                    <div class="place-rating">
                        <span class="stars">${stars}</span>
                        <span>${rating.toFixed(1)} ${totalReviews ? `(${totalReviews} reviews)` : ""}</span>
                    </div>
                `;
            }

            // Phone HTML if available
            let phoneHtml = "";
            if (phone) {
                phoneHtml = `<div class="place-phone">📞 ${phone}</div>`;
            }

            // Create doctor card
            const card = document.createElement("div");
            card.className = "place-card";

            card.innerHTML = `
                <div class="place-name">${name}</div>
                <div class="place-address">${vicinity}</div>
                ${ratingHtml}
                ${phoneHtml}
                <a target="_blank" href="${mapsUrl}" class="map-link-btn">Open in Google Maps</a>
            `;

            listEl.appendChild(card);
        });
    });
}
