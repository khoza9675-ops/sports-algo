// script.js

// Function to sort a table by a column
function sortTable(tableId, colIndex) {
    const table = document.getElementById(tableId);
    let switching = true;
    let dir = "asc";
    
    while (switching) {
        switching = false;
        const rows = table.rows;
        for (let i = 1; i < rows.length - 1; i++) {
            let shouldSwitch = false;
            let x = rows[i].getElementsByTagName("TD")[colIndex];
            let y = rows[i + 1].getElementsByTagName("TD")[colIndex];
            
            if (dir === "asc") {
                if (Number(x.innerHTML) > Number(y.innerHTML)) {
                    shouldSwitch = true;
                    break;
                }
            } else if (dir === "desc") {
                if (Number(x.innerHTML) < Number(y.innerHTML)) {
                    shouldSwitch = true;
                    break;
                }
            }
        }
        if (shouldSwitch) {
            rows[i].parentNode.insertBefore(rows[i + 1], rows[i]);
            switching = true;
        } else {
            if (dir === "asc") {
                dir = "desc";
                switching = true;
            }
        }
    }
}

// Function to color EV dynamically
function colorEV() {
    document.querySelectorAll(".ev").forEach(cell => {
        const val = parseFloat(cell.innerHTML);
        if (val > 0) {
            cell.classList.add("green");
            cell.classList.remove("red");
        } else {
            cell.classList.add("red");
            cell.classList.remove("green");
        }
    });
}

// Function to highlight ML picks
function highlightML() {
    document.querySelectorAll(".ml").forEach(cell => {
        if (cell.innerHTML === "Yes") {
            cell.classList.add("ml-bet");
        } else {
            cell.classList.remove("ml-bet");
        }
    });
}

// Call these functions after table update
function updateTables() {
    colorEV();
    highlightML();
}

// Auto-refresh data every 30 seconds
setInterval(() => {
    fetch("/odds/live")
        .then(response => response.json())
        .then(data => {
            // Populate your table dynamically here
            // Example: assume you have tbody with id="liveOddsTable"
            const tbody = document.getElementById("liveOddsTable");
            tbody.innerHTML = "";
            data.forEach(match => {
                const row = document.createElement("tr");
                row.innerHTML = `
                    <td>${match.home}</td>
                    <td>${match.away}</td>
                    <td class="ev">${match.ev_home.toFixed(2)}</td>
                    <td class="ev">${match.ev_draw.toFixed(2)}</td>
                    <td class="ev">${match.ev_away.toFixed(2)}</td>
                    <td class="ml">${match.ml_recommendation}</td>
                `;
                tbody.appendChild(row);
            });
            updateTables();
        });
}, 30000);  // 30 sec


