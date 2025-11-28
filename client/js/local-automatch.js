// Local 2-Player Auto-Match Script
(function() {
    // Parse player number from URL
    var urlParams = new URLSearchParams(window.location.search);
    var playerNum = parseInt(urlParams.get('player')) || 0;
    
    if (!playerNum) return; // Not in local 2P mode
    
    var playerName = 'Player' + playerNum;
    var isP1 = playerNum === 1;
    var hasSetName = false;
    var hasNotifiedReady = false;
    
    console.log('[Local 2P] Initializing as', playerName);
    
    // Wait for app to be ready
    function waitForApp() {
        if (typeof app === 'undefined' || !app.socket) {
            setTimeout(waitForApp, 100);
            return;
        }
        
        // Wait for socket to open
        app.on('init:socketopened', function() {
            console.log('[Local 2P] Socket opened');
            
            // Set name after a short delay
            setTimeout(function() {
                if (!hasSetName) {
                    hasSetName = true;
                    console.log('[Local 2P] Setting name to', playerName);
                    app.send('/trn ' + playerName);
                    
                    // Notify parent that we're ready after name is set
                    setTimeout(notifyReady, 500);
                }
            }, 300);
        });
        
        // Auto-accept challenges (for P2)
        if (!isP1) {
            // Override the challenge notification to auto-accept
            var origUpdateSearch = app.rooms[''].updateSearch;
            app.rooms[''].updateSearch = function(data) {
                origUpdateSearch.call(this, data);
                
                // Check for incoming challenges
                if (this.challengesFrom) {
                    for (var userid in this.challengesFrom) {
                        console.log('[Local 2P] Auto-accepting challenge from', userid);
                        setTimeout(function() {
                            app.send('/accept ' + userid);
                        }, 500);
                    }
                }
            };
        }
    }
    
    function notifyReady() {
        if (hasNotifiedReady) return;
        hasNotifiedReady = true;
        
        console.log('[Local 2P] Notifying parent ready');
        if (window.parent !== window) {
            window.parent.postMessage({
                type: 'pokemon-showdown-ready',
                player: playerNum
            }, '*');
        }
    }
    
    // Listen for commands from parent
    window.addEventListener('message', function(e) {
        if (e.data.type === 'pokemon-showdown-challenge' && isP1) {
            console.log('[Local 2P] Challenging', e.data.target, 'to', e.data.format);
            app.send('/challenge ' + e.data.target + ', ' + e.data.format);
        }
    });
    
    waitForApp();
})();

