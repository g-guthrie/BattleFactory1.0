/**
 * LLM Battle Harness for Pokemon Showdown
 * Enhanced with comprehensive state extraction from showdex-llm architecture
 * Handles doubles battles with target selection, terastallization, switches
 */

(function() {
    'use strict';

    // ==================== CONFIGURATION ====================
    
    const DEBUG = true; // Set to true to add visible button indices
    
    const SYSTEM_PROMPT = `You are a Pokemon battle AI for doubles battles.

OUTPUT FORMAT (use EXACTLY this - numbers only, no move names):
SLOT_A: MOVE <number> TARGET <target>
SLOT_B: MOVE <number> TARGET <target>

WHERE:
- <number> = 1, 2, 3, or 4 (the move's position in the list)
- <target> = +1 (right opponent) or +2 (left opponent)

EXAMPLES OF CORRECT OUTPUT:
SLOT_A: MOVE 1 TARGET +1
SLOT_B: MOVE 3 TARGET +2

SLOT_A: MOVE 2
SLOT_B: SWITCH 3

EXAMPLES OF WRONG OUTPUT (DO NOT DO THIS):
SLOT_A: THUNDERBOLT TARGET +1  <- WRONG, use MOVE 3 not move name
SLOT_A: MOVE Thunderbolt <- WRONG, use number not name

OTHER COMMANDS:
- SWITCH <number> (switch to Nth bench Pokemon, 3-6)
- PASS (only if that slot doesn't need action)
- Add TERA after target to terastallize

IMPORTANT: Use move NUMBERS (1-4) not move names!`;

    // LLM Provider configurations
    const PROVIDERS = {
        ollama: {
            endpoint: 'http://localhost:11434/api/generate',
            local: true,
            formatRequest: (model, systemPrompt, userPrompt) => ({
                model: model,
                prompt: systemPrompt + '\n\n' + userPrompt,
                stream: false,
                options: { temperature: 0.3 }
            }),
            parseResponse: (data) => data.response
        },
        openai: {
            endpoint: 'https://api.openai.com/v1/chat/completions',
            formatRequest: (model, systemPrompt, userPrompt) => ({
                model: model,
                messages: [
                    { role: 'system', content: systemPrompt },
                    { role: 'user', content: userPrompt }
                ],
                max_tokens: 150,
                temperature: 0.3
            }),
            parseResponse: (data) => data.choices[0].message.content
        },
        anthropic: {
            endpoint: 'https://api.anthropic.com/v1/messages',
            formatRequest: (model, systemPrompt, userPrompt) => ({
                model: model,
                system: systemPrompt,
                messages: [{ role: 'user', content: userPrompt }],
                max_tokens: 150
            }),
            parseResponse: (data) => data.content[0].text
        },
        xai: {
            endpoint: 'https://api.x.ai/v1/chat/completions',
            formatRequest: (model, systemPrompt, userPrompt) => ({
                model: model,
                messages: [
                    { role: 'system', content: systemPrompt },
                    { role: 'user', content: userPrompt }
                ],
                max_tokens: 150,
                temperature: 0.3
            }),
            parseResponse: (data) => data.choices[0].message.content
        }
    };

    // ==================== LOCAL BROWSER LLM (transformers.js) ====================
    
    let localPipeline = null;
    let localModelLoading = false;
    let modelLoadProgress = 0;
    
    // Broadcast loading progress to parent
    function updateLoadProgress(progress, status) {
        modelLoadProgress = progress;
        try {
            if (window.parent && window.parent.updateModelProgress) {
                window.parent.updateModelProgress(progress, status);
            }
        } catch(e) {}
        console.log(`[Local LLM] ${status} (${Math.round(progress * 100)}%)`);
    }
    
    async function loadLocalModel() {
        if (localPipeline) return localPipeline;
        if (localModelLoading) {
            // Wait for existing load
            while (localModelLoading) {
                await new Promise(r => setTimeout(r, 100));
            }
            return localPipeline;
        }
        
        localModelLoading = true;
        updateLoadProgress(0, 'Initializing Phi-3-mini (2GB, first load downloads model)...');
        
        try {
            // Import transformers.js
            const { pipeline, env } = await import('../lib/transformers.min.js');
            
            // Configure for local caching
            env.allowLocalModels = false;
            env.useBrowserCache = true;
            
            updateLoadProgress(0.1, 'Loading Phi-3-mini-4k-instruct...');
            
            // Load Phi-3-mini - Microsoft's best small model (~2GB quantized)
            // Using Xenova's conversion which is optimized for transformers.js
            localPipeline = await pipeline('text-generation', 'Xenova/Phi-3-mini-4k-instruct', {
                dtype: 'q4',  // 4-bit quantization (~500MB instead of 2GB)
                device: 'webgpu',  // Use GPU if available
                progress_callback: (progress) => {
                    if (progress.status === 'downloading') {
                        updateLoadProgress(0.1 + (progress.progress / 100) * 0.8, 
                            `Downloading: ${progress.file} (${Math.round(progress.progress)}%)`);
                    } else if (progress.status === 'loading') {
                        updateLoadProgress(0.9, 'Loading model into memory...');
                    }
                }
            });
            
            updateLoadProgress(1, 'Phi-3-mini ready!');
            console.log('[Local LLM] Phi-3-mini loaded successfully!');
            return localPipeline;
        } catch (error) {
            console.error('[Local LLM] WebGPU load failed, trying CPU:', error);
            updateLoadProgress(0.5, 'WebGPU failed, trying CPU fallback...');
            
            // Fallback to CPU/WASM if WebGPU fails
            try {
                const { pipeline, env } = await import('../lib/transformers.min.js');
                env.allowLocalModels = false;
                env.useBrowserCache = true;
                
                localPipeline = await pipeline('text-generation', 'Xenova/Phi-3-mini-4k-instruct', {
                    dtype: 'q4',
                    progress_callback: (progress) => {
                        if (progress.status === 'downloading') {
                            updateLoadProgress(0.5 + (progress.progress / 100) * 0.4, 
                                `Downloading: ${progress.file} (${Math.round(progress.progress)}%)`);
                        }
                    }
                });
                updateLoadProgress(1, 'Phi-3-mini ready (CPU mode)');
                console.log('[Local LLM] Phi-3-mini loaded (CPU fallback)');
                return localPipeline;
            } catch (e2) {
                console.error('[Local LLM] CPU fallback also failed:', e2);
                updateLoadProgress(0, 'Failed to load model: ' + e2.message);
                throw e2;
            }
        } finally {
            localModelLoading = false;
        }
    }
    
    async function callLocalLLM(userPrompt) {
        const generator = await loadLocalModel();
        
        // Phi-3 uses a specific chat format
        const fullPrompt = `<|system|>
${SYSTEM_PROMPT}<|end|>
<|user|>
${userPrompt}<|end|>
<|assistant|>
`;
        
        console.log('[Local LLM] Generating response...');
        const result = await generator(fullPrompt, {
            max_new_tokens: 150,
            temperature: 0.3,
            do_sample: true,
            return_full_text: false,
        });
        
        const response = result[0].generated_text;
        console.log('[Local LLM] Response:', response);
        return response;
    }

    // ==================== DEBUG LOGGING ====================
    
    function log(message, type = 'info', player = null) {
        console.log(`[LLM P${player}] ${message}`);
        // Send to parent debug panel - fail loudly if parent not available
        if (window.parent && window.parent !== window && window.parent.addLog && player) {
            window.parent.addLog(player, message, type);
        }
    }
    
    function updateParentTranscript(player, data) {
        // FAIL LOUDLY - no silent catches
        if (!window.parent || window.parent === window) {
            throw new Error(`[LLM P${player}] No parent window - running outside iframe?`);
        }
        if (!window.parent.updateTranscript) {
            throw new Error(`[LLM P${player}] Parent missing updateTranscript function`);
        }
        window.parent.updateTranscript(player, data);
        console.log(`[LLM P${player}] Transcript sent to parent`);
    }

    // ==================== BASE STATS DATABASE ====================
    
    // Cache for species base stats (loaded from Dex)
    const baseStatsCache = {};
    
    function getBaseStats(speciesName) {
        if (!speciesName) return null;
        
        // Check cache first
        const cacheKey = speciesName.toLowerCase().replace(/[^a-z0-9]/g, '');
        if (baseStatsCache[cacheKey]) return baseStatsCache[cacheKey];
        
        // Try to get from Dex
        try {
            if (window.Dex && window.Dex.species) {
                const species = window.Dex.species.get(speciesName);
                if (species && species.baseStats) {
                    baseStatsCache[cacheKey] = species.baseStats;
                    return species.baseStats;
                }
            }
            // Try BattlePokedex as fallback
            if (window.BattlePokedex) {
                const id = speciesName.toLowerCase().replace(/[^a-z0-9]/g, '');
                const data = window.BattlePokedex[id];
                if (data && data.baseStats) {
                    baseStatsCache[cacheKey] = data.baseStats;
                    return data.baseStats;
                }
            }
        } catch(e) {}
        
        return null;
    }
    
    function getPossibleAbilities(speciesName) {
        try {
            if (window.Dex && window.Dex.species) {
                const species = window.Dex.species.get(speciesName);
                if (species && species.abilities) {
                    const abilities = [];
                    if (species.abilities['0']) abilities.push(species.abilities['0']);
                    if (species.abilities['1']) abilities.push(species.abilities['1']);
                    if (species.abilities['H']) abilities.push(species.abilities['H']);
                    return abilities;
                }
            }
            if (window.BattlePokedex) {
                const id = speciesName.toLowerCase().replace(/[^a-z0-9]/g, '');
                const data = window.BattlePokedex[id];
                if (data && data.abilities) {
                    const abilities = [];
                    if (data.abilities['0']) abilities.push(data.abilities['0']);
                    if (data.abilities['1']) abilities.push(data.abilities['1']);
                    if (data.abilities['H']) abilities.push(data.abilities['H']);
                    return abilities;
                }
            }
        } catch(e) {}
        return [];
    }
    
    /**
     * Get Pokemon types from Dex
     */
    function getTypes(speciesName) {
        try {
            if (window.Dex && window.Dex.species) {
                const species = window.Dex.species.get(speciesName);
                if (species && species.types) {
                    return species.types;
                }
            }
            if (window.BattlePokedex) {
                const id = speciesName.toLowerCase().replace(/[^a-z0-9]/g, '');
                const data = window.BattlePokedex[id];
                if (data && data.types) {
                    return data.types;
                }
            }
        } catch(e) {}
        return [];
    }

    // ==================== SPEED RANGE CALCULATOR ====================
    
    /**
     * Calculate possible speed range for an opponent Pokemon
     * Based on: base speed, level, possible natures, EVs 0-252
     */
    function calculateSpeedRange(speciesName, level) {
        const baseStats = getBaseStats(speciesName);
        if (!baseStats || !baseStats.spe) {
            return { min: '???', max: '???' };
        }
        
        const baseSpe = baseStats.spe;
        level = level || 100;
        
        // Formula: ((2 * Base + IV + EV/4) * Level / 100 + 5) * Nature
        // Min: 0 IV, 0 EV, 0.9 nature (hindering)
        // Max: 31 IV, 252 EV, 1.1 nature (boosting)
        
        const minSpeed = Math.floor((Math.floor((2 * baseSpe + 0 + 0) * level / 100) + 5) * 0.9);
        const maxSpeed = Math.floor((Math.floor((2 * baseSpe + 31 + 63) * level / 100) + 5) * 1.1);
        
        return { min: minSpeed, max: maxSpeed, base: baseSpe };
    }
    
    /**
     * Calculate effective speed with all modifiers applied
     * @param {Object} pokemon - Pokemon data with stats
     * @param {Object} sideConditions - Side conditions (tailwind, etc.)
     * @param {Object} field - Field conditions (trick room, etc.)
     * @returns {Object} - { speed: number, modifiers: string[] }
     */
    function calculateEffectiveSpeed(pokemon, sideConditions, field) {
        const baseSpeed = pokemon.stats?.spe || 0;
        if (!baseSpeed || baseSpeed === '?') return { speed: '?', modifiers: [] };
        
        let speed = baseSpeed;
        const modifiers = [];
        
        // Apply stat boosts (6 stages = 4x, -6 = 0.25x)
        const boost = pokemon.boosts?.spe || 0;
        if (boost !== 0) {
            if (boost > 0) {
                speed = Math.floor(speed * (2 + boost) / 2);
                modifiers.push(`+${boost} boost`);
            } else {
                speed = Math.floor(speed * 2 / (2 - boost));
                modifiers.push(`${boost} boost`);
            }
        }
        
        // Paralysis halves speed (except Quick Feet ability)
        const ability = (pokemon.ability || '').toLowerCase();
        if (pokemon.status === 'par' && ability !== 'quickfeet') {
            speed = Math.floor(speed * 0.5);
            modifiers.push('Paralysis');
        }
        
        // Choice Scarf (+50% speed)
        const item = (pokemon.item || '').toLowerCase().replace(/\s/g, '');
        if (item === 'choicescarf') {
            speed = Math.floor(speed * 1.5);
            modifiers.push('Choice Scarf');
        }
        
        // Speed-halving items
        const slowItems = ['ironball', 'machobrace', 'poweranklet', 'powerband', 
                          'powerbelt', 'powerbracer', 'powerlens', 'powerweight'];
        if (slowItems.includes(item)) {
            speed = Math.floor(speed * 0.5);
            modifiers.push(pokemon.item);
        }
        
        // Tailwind doubles speed
        if (sideConditions?.tailwind?.active) {
            speed = Math.floor(speed * 2);
            modifiers.push('Tailwind');
        }
        
        // Speed-boosting abilities
        if (ability === 'swiftswim' && field?.weather?.toLowerCase().includes('rain')) {
            speed = Math.floor(speed * 2);
            modifiers.push('Swift Swim');
        } else if (ability === 'chlorophyll' && field?.weather?.toLowerCase().includes('sun')) {
            speed = Math.floor(speed * 2);
            modifiers.push('Chlorophyll');
        } else if (ability === 'sandrush' && field?.weather?.toLowerCase().includes('sand')) {
            speed = Math.floor(speed * 2);
            modifiers.push('Sand Rush');
        } else if (ability === 'slushrush' && field?.weather?.toLowerCase().includes('snow')) {
            speed = Math.floor(speed * 2);
            modifiers.push('Slush Rush');
        } else if (ability === 'surgesurfer' && field?.terrain?.toLowerCase().includes('electric')) {
            speed = Math.floor(speed * 2);
            modifiers.push('Surge Surfer');
        } else if (ability === 'unburden' && pokemon.unburden) {
            speed = Math.floor(speed * 2);
            modifiers.push('Unburden');
        }
        
        // Quick Feet boosts speed when statused
        if (ability === 'quickfeet' && pokemon.status) {
            speed = Math.floor(speed * 1.5);
            modifiers.push('Quick Feet');
        }
        
        // Protosynthesis/Quark Drive speed boost (if boosted stat is speed)
        if ((ability === 'protosynthesis' || ability === 'quarkdrive') && pokemon.protoBoost === 'spe') {
            speed = Math.floor(speed * 1.5);
            modifiers.push(ability === 'protosynthesis' ? 'Protosynthesis' : 'Quark Drive');
        }
        
        return { speed: Math.floor(speed), modifiers };
    }

    // ==================== ENHANCED STATE EXTRACTION ====================

    /**
     * Extract comprehensive battle state with full own-Pokemon info
     * and known-only opponent info
     */
    function extractBattleState(battleRoom, playerNum) {
        const battle = battleRoom.battle;
        const request = battleRoom.request;
        
        if (!request || !battle) {
            return null;
        }

        const state = {
            turn: battle.turn,
            format: battle.tier || 'Unknown Format',
            playerNum: playerNum,
            
            // Field conditions
            weather: null,
            weatherTurns: null,
            weatherSource: null,  // 'ability' or 'move'
            terrain: null,
            terrainTurns: null,
            terrainSource: null,
            // Room effects
            trickRoom: { active: false, turns: null },
            magicRoom: { active: false, turns: null },
            wonderRoom: { active: false, turns: null },
            gravity: { active: false, turns: null },
            
            // Side conditions (with turn counters where applicable)
            mySide: {
                // Hazards
                stealthRock: false,
                spikes: 0,
                toxicSpikes: 0,
                stickyWeb: false,
                steelsurge: false,
                // Screens (with turns)
                reflect: { active: false, turns: null },
                lightScreen: { active: false, turns: null },
                auroraVeil: { active: false, turns: null },
                // Speed control
                tailwind: { active: false, turns: null },
                // Protection
                safeguard: { active: false, turns: null },
                mist: { active: false, turns: null },
                luckyChant: { active: false, turns: null },
                // Doubles support
                helpingHand: false,
                friendGuard: false,
                battery: false,
                powerSpot: false
            },
            oppSide: {
                // Hazards
                stealthRock: false,
                spikes: 0,
                toxicSpikes: 0,
                stickyWeb: false,
                steelsurge: false,
                // Screens (with turns)
                reflect: { active: false, turns: null },
                lightScreen: { active: false, turns: null },
                auroraVeil: { active: false, turns: null },
                // Speed control
                tailwind: { active: false, turns: null },
                // Protection
                safeguard: { active: false, turns: null },
                mist: { active: false, turns: null },
                luckyChant: { active: false, turns: null },
                // Doubles support
                helpingHand: false,
                friendGuard: false,
                battery: false,
                powerSpot: false
            },
            
            // Pokemon
            myActive: [],
            oppActive: [],
            myTeam: [],  // Full team with complete stats
            
            // Action context
            forceSwitch: false,
            forceSwitchSlots: [],
            canTera: false
        };

        // Extract weather and terrain
        if (battle.weather && battle.weather !== 'none') {
            state.weather = battle.weather;
            // Try to get turns remaining
            if (battle.weatherTimeLeft) state.weatherTurns = battle.weatherTimeLeft;
        }
        if (battle.terrain && battle.terrain !== 'none') {
            state.terrain = battle.terrain;
            if (battle.terrainTimeLeft) state.terrainTurns = battle.terrainTimeLeft;
        }
        
        // Extract room effects from pseudoWeather
        if (battle.pseudoWeather) {
            for (const [pw, data] of Object.entries(battle.pseudoWeather)) {
                const pwLower = pw.toLowerCase();
                // data is typically [id, minDuration, maxDuration] or [id, turns]
                const turns = Array.isArray(data) && data.length > 1 ? data[1] : null;
                
                if (pwLower.includes('trickroom')) {
                    state.trickRoom = { active: true, turns: turns };
                } else if (pwLower.includes('magicroom')) {
                    state.magicRoom = { active: true, turns: turns };
                } else if (pwLower.includes('wonderroom')) {
                    state.wonderRoom = { active: true, turns: turns };
                } else if (pwLower.includes('gravity')) {
                    state.gravity = { active: true, turns: turns };
                }
            }
        }

        // Extract side conditions
        extractSideConditions(battle, state);

        // FORCE SWITCH MODE
        if (request.forceSwitch) {
            state.forceSwitch = true;
            request.forceSwitch.forEach((needsSwitch, slotIndex) => {
                const slot = slotIndex === 0 ? 'A' : 'B';
                if (needsSwitch) {
                    state.forceSwitchSlots.push(slot);
                    state.myActive.push({
                        slot: slot,
                        fainted: true,
                        needsReplacement: true
                    });
                } else {
                    const pokemon = request.side.pokemon[slotIndex];
                    if (pokemon && !pokemon.condition.includes('fnt')) {
                        state.myActive.push(extractOwnPokemonBasic(pokemon, slot, slotIndex));
                    }
                }
            });
        }
        // NORMAL TURN - extract active Pokemon with full details
        else if (request.active) {
            request.active.forEach((active, slotIndex) => {
                const slot = slotIndex === 0 ? 'A' : 'B';
                if (!active) {
                    state.myActive.push({ slot, fainted: true });
                    return;
                }
                
                const pokemon = request.side.pokemon[slotIndex];
                const activeData = extractOwnActivePokemon(pokemon, active, slot, slotIndex, state);
                if (activeData.canTera) state.canTera = true;
                state.myActive.push(activeData);
            });
        }

        // Extract full team info (with complete stats)
        if (request.side && request.side.pokemon) {
            request.side.pokemon.forEach((pokemon, index) => {
                state.myTeam.push(extractOwnPokemonFull(pokemon, index));
            });
        }

        // Extract opponent's visible Pokemon (KNOWN INFO ONLY)
        extractOpponentPokemon(battle, state);

        return state;
    }
    
    /**
     * Extract basic own Pokemon info (for force switch display)
     */
    function extractOwnPokemonBasic(pokemon, slot, index) {
        const condition = parseCondition(pokemon.condition);
        return {
            slot: slot,
            index: index + 1,
            name: pokemon.ident.split(': ')[1],
            species: pokemon.details.split(',')[0],
            hp: condition.hp,
            maxHp: condition.maxHp,
            hpPercent: condition.percent,
            status: condition.status,
            fainted: condition.hp <= 0
        };
    }
    
    /**
     * Extract full own active Pokemon with moves and all details
     */
    function extractOwnActivePokemon(pokemon, active, slot, index, state) {
        const condition = parseCondition(pokemon.condition);
        const stats = pokemon.stats || {};
        const item = pokemon.item || 'none';
        const itemLower = item.toLowerCase().replace(/\s/g, '');
        
        // Detect choice lock
        let choiceLocked = false;
        let choiceLockedMove = null;
        const choiceItems = ['choiceband', 'choicescarf', 'choicespecs'];
        
        if (choiceItems.includes(itemLower)) {
            // Check if a move has been used (from moveTrack or lastMove)
            const lastMove = pokemon.lastMove || (pokemon.moveTrack && pokemon.moveTrack[0] && pokemon.moveTrack[0][0]);
            if (lastMove) {
                choiceLocked = true;
                choiceLockedMove = lastMove;
            }
        }
        
        // Prepare pokemon object for effective speed calc
        const pokemonForSpeedCalc = {
            stats: stats,
            boosts: extractBoosts(pokemon),
            status: condition.status,
            ability: pokemon.ability || pokemon.baseAbility,
            item: item
        };
        
        // Calculate effective speed
        const effectiveSpeedData = calculateEffectiveSpeed(
            pokemonForSpeedCalc, 
            state?.mySide, 
            { weather: state?.weather, terrain: state?.terrain }
        );
        
        // Get species name and types
        const speciesName = pokemon.details.split(',')[0];
        const types = getTypes(speciesName);
        
        const data = {
            slot: slot,
            index: index + 1,
            name: pokemon.ident.split(': ')[1],
            species: speciesName,
            types: types,  // Pokemon types (e.g., ['Fire', 'Flying'])
            level: extractLevel(pokemon.details),
            
            // HP
            hp: condition.hp,
            maxHp: condition.maxHp,
            hpPercent: condition.percent,
            status: condition.status,
            // Status turn tracking
            sleepTurns: condition.status === 'slp' ? (pokemon.statusData?.sleepTurns || pokemon.sleepCounter || null) : null,
            toxicCounter: condition.status === 'tox' ? (pokemon.statusData?.toxicTurns || pokemon.toxicCounter || 1) : null,
            fainted: condition.hp <= 0,
            
            // Full stats (from request)
            stats: {
                atk: stats.atk || '?',
                def: stats.def || '?',
                spa: stats.spa || '?',
                spd: stats.spd || '?',
                spe: stats.spe || '?'
            },
            
            // Effective speed with all modifiers
            effectiveSpeed: effectiveSpeedData.speed,
            speedModifiers: effectiveSpeedData.modifiers,
            
            // Ability and Item
            ability: pokemon.ability || pokemon.baseAbility || '?',
            item: item,
            itemRevealed: true,  // Own Pokemon's item is always known
            choiceLocked: choiceLocked,
            choiceLockedMove: choiceLockedMove,
            
            // Tera
            canTera: !!active.canTerastallize,
            teraType: active.canTerastallize || null,
            terastallized: pokemon.terastallized || false,
            
            // Moves with full info
            moves: [],
            lastMove: pokemon.lastMove || null,
            
            // Status
            trapped: !!active.trapped,
            boosts: pokemonForSpeedCalc.boosts,
            volatiles: extractVolatiles(pokemon)
        };
        
        // Extract moves with PP
        if (active.moves) {
            active.moves.forEach((move, moveIndex) => {
                const isLockedMove = choiceLocked && choiceLockedMove && 
                    (move.id === choiceLockedMove || move.move === choiceLockedMove);
                
                data.moves.push({
                    index: moveIndex + 1,
                    name: move.move,
                    id: move.id,
                    pp: move.pp,
                    maxpp: move.maxpp,
                    type: move.type || null,
                    target: move.target,
                    disabled: !!move.disabled,
                    needsTarget: needsTargetSelection(move.target),
                    choiceLocked: isLockedMove
                });
            });
        }
        
        return data;
    }
    
    /**
     * Extract complete own Pokemon info for team roster
     */
    function extractOwnPokemonFull(pokemon, index) {
        const condition = parseCondition(pokemon.condition);
        const stats = pokemon.stats || {};
        const speciesName = pokemon.details.split(',')[0];
        const baseStats = getBaseStats(speciesName);
        const types = getTypes(speciesName);
        
        return {
            index: index + 1,
            name: pokemon.ident.split(': ')[1],
            species: speciesName,
            types: types,  // Pokemon types
            level: extractLevel(pokemon.details),
            
            // HP
            hp: condition.hp,
            maxHp: condition.maxHp,
            hpPercent: condition.percent,
            status: condition.status,
            active: pokemon.active || false,
            fainted: condition.hp <= 0 || pokemon.condition.includes('fnt'),
            
            // Full stats
            stats: {
                hp: stats.hp || condition.maxHp || '?',
                atk: stats.atk || '?',
                def: stats.def || '?',
                spa: stats.spa || '?',
                spd: stats.spd || '?',
                spe: stats.spe || '?'
            },
            
            // Base stats for reference
            baseStats: baseStats || null,
            
            // Ability, Item, Tera
            ability: pokemon.ability || pokemon.baseAbility || '?',
            item: pokemon.item || 'none',
            teraType: pokemon.teraType || null,
            
            // All moves
            moves: pokemon.moves || []
        };
    }
    
    /**
     * Extract opponent Pokemon (REVEALED INFO ONLY)
     */
    function extractOpponentPokemon(battle, state) {
        const farSide = battle.farSide || (battle.sides ? battle.sides[1] : null);
        if (!farSide) return;
        
        // Active Pokemon
        if (farSide.active) {
            farSide.active.forEach((pokemon, index) => {
                const slot = index === 0 ? 'OPP1' : 'OPP2';
                
                if (!pokemon || pokemon.fainted) {
                    state.oppActive.push({ slot, fainted: true });
                    return;
                }
                
                const species = pokemon.speciesForme || pokemon.species || 'Unknown';
                const level = pokemon.level || 100;
                const types = getTypes(species);
                const speedRange = calculateSpeedRange(species, level);
                const possibleAbilities = getPossibleAbilities(species);
                
                // Check for choice lock on opponent
                let oppChoiceLocked = false;
                let oppChoiceLockedMove = null;
                const oppItem = pokemon.item || pokemon.prevItem || null;
                const oppItemLower = oppItem ? oppItem.toLowerCase().replace(/\s/g, '') : '';
                const choiceItems = ['choiceband', 'choicescarf', 'choicespecs'];
                
                if (oppItem && choiceItems.includes(oppItemLower)) {
                    const lastMove = pokemon.lastMove || (pokemon.moveTrack && pokemon.moveTrack[0] && pokemon.moveTrack[0][0]);
                    if (lastMove) {
                        oppChoiceLocked = true;
                        oppChoiceLockedMove = lastMove;
                    }
                }
                
                state.oppActive.push({
                    slot: slot,
                    name: pokemon.name || species,
                    species: species,
                    types: types,  // Pokemon types
                    level: level,
                    
                    // HP (percentage only - we don't know exact)
                    hpPercent: pokemon.hp !== undefined ? 
                        Math.round(pokemon.hp * 100 / (pokemon.maxhp || 100)) : '?',
                    
                    // Status (with turn tracking when visible)
                    status: pokemon.status || null,
                    sleepTurns: pokemon.status === 'slp' ? (pokemon.statusData?.sleepTurns || pokemon.sleepCounter || null) : null,
                    toxicCounter: pokemon.status === 'tox' ? (pokemon.statusData?.toxicTurns || pokemon.toxicCounter || null) : null,
                    fainted: false,
                    
                    // REVEALED ability only
                    ability: pokemon.ability || null,
                    abilityRevealed: !!pokemon.ability,
                    possibleAbilities: possibleAbilities,
                    
                    // REVEALED item only (or previous item if consumed/knocked off)
                    item: pokemon.item || null,
                    prevItem: pokemon.prevItem || null,  // Item that was consumed/knocked off
                    itemRevealed: !!(pokemon.item || pokemon.prevItem),
                    choiceLocked: oppChoiceLocked,
                    choiceLockedMove: oppChoiceLockedMove,
                    
                    // REVEALED moves only (from moveTrack or what we've seen)
                    revealedMoves: extractRevealedMoves(pokemon),
                    lastMove: pokemon.lastMove || null,
                    
                    // Speed range (calculated from base stats)
                    speedRange: speedRange,
                    
                    // Boosts
                    boosts: extractBoosts(pokemon),
                    
                    // Volatiles
                    volatiles: extractVolatiles(pokemon),
                    
                    // Tera
                    terastallized: pokemon.terastallized || null
                });
            });
        }
        
        // Also track seen but not active Pokemon
        if (farSide.pokemon) {
            farSide.pokemon.forEach((pokemon, index) => {
                if (!pokemon) return;
                
                // Skip if already in active
                const isActive = farSide.active && farSide.active.some(a => 
                    a && (a.speciesForme === pokemon.speciesForme || a.name === pokemon.name)
                );
                if (isActive) return;
                
                // Only add if revealed (has been seen)
                if (pokemon.speciesForme) {
                    const species = pokemon.speciesForme;
                    const types = getTypes(species);
                    const speedRange = calculateSpeedRange(species, pokemon.level || 100);
                    
                    state.oppActive.push({
                        slot: 'BENCH',
                        species: species,
                        types: types,
                        level: pokemon.level || 100,
                        hpPercent: pokemon.fainted ? 0 : (pokemon.hp !== undefined ? 
                            Math.round(pokemon.hp * 100 / (pokemon.maxhp || 100)) : '?'),
                        fainted: pokemon.fainted || false,
                        revealedMoves: extractRevealedMoves(pokemon),
                        ability: pokemon.ability || null,
                        item: pokemon.item || null,
                        prevItem: pokemon.prevItem || null,
                        speedRange: speedRange
                    });
                }
            });
        }
    }
    
    /**
     * Extract revealed moves from a Pokemon
     */
    function extractRevealedMoves(pokemon) {
        const moves = [];
        
        // moveTrack contains moves that have been used
        if (pokemon.moveTrack) {
            pokemon.moveTrack.forEach(track => {
                if (track && track[0]) {
                    moves.push(track[0]);
                }
            });
        }
        
        // Also check moves array if it exists
        if (pokemon.moves) {
            pokemon.moves.forEach(move => {
                if (move && !moves.includes(move)) {
                    moves.push(move);
                }
            });
        }
        
        return moves;
    }
    
    /**
     * Extract stat boosts
     */
    function extractBoosts(pokemon) {
        if (!pokemon.boosts) return null;
        
        const boosts = {};
        let hasBoosts = false;
        
        for (const stat of ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion']) {
            if (pokemon.boosts[stat] && pokemon.boosts[stat] !== 0) {
                boosts[stat] = pokemon.boosts[stat];
                hasBoosts = true;
            }
        }
        
        return hasBoosts ? boosts : null;
    }
    
    /**
     * Known volatile durations for reference
     */
    const VOLATILE_DURATIONS = {
        confusion: 4,
        taunt: 3,
        encore: 3,
        disable: 4,
        healblock: 5,
        embargo: 5,
        perishsong: 3,
        yawn: 1,
        magnetrise: 5,
        telekinesis: 3,
    };
    
    /**
     * Extract enhanced volatile status effects from a Pokemon
     * Returns structured object with all important volatiles
     */
    function extractVolatiles(pokemon) {
        const v = pokemon.volatiles || {};
        
        // Helper to check if volatile exists
        const has = (name) => !!v[name];
        
        // Helper to get volatile data
        const getData = (name, idx = 1) => {
            const effect = v[name];
            if (!effect || !Array.isArray(effect) || effect.length <= idx) return null;
            return effect[idx] != null ? effect[idx] : null;
        };
        
        const volatiles = {
            // Taunt - prevents status moves
            taunt: has('taunt'),
            tauntTurns: has('taunt') ? (VOLATILE_DURATIONS.taunt) : null,
            
            // Encore - locked into a move
            encore: has('encore'),
            encoreMove: getData('encore', 1),
            encoreTurns: has('encore') ? (VOLATILE_DURATIONS.encore) : null,
            
            // Disable - one move disabled
            disable: has('disable'),
            disabledMove: getData('disable', 1),
            disableTurns: has('disable') ? (VOLATILE_DURATIONS.disable) : null,
            
            // Confusion
            confusion: has('confusion'),
            confusionTurns: has('confusion') ? (parseInt(getData('confusion')) || VOLATILE_DURATIONS.confusion) : null,
            
            // Yawn - will sleep next turn
            yawn: has('yawn'),
            
            // Perish Song counter
            perishsong: has('perishsong'),
            perishCount: has('perishsong') ? (parseInt(getData('perishsong')) || 3) : null,
            
            // Substitute
            substitute: has('substitute'),
            
            // Leech Seed
            leechseed: has('leechseed'),
            
            // Aqua Ring (healing)
            aquaring: has('aquaring'),
            
            // Ingrain (healing + can't switch)
            ingrain: has('ingrain'),
            
            // Magnet Rise (ground immunity)
            magnetrise: has('magnetrise'),
            magnetriseTurns: has('magnetrise') ? 5 : null,
            
            // Focus Energy (crit boost)
            focusenergy: has('focusenergy'),
            
            // Destiny Bond
            destinybond: has('destinybond'),
            
            // Curse (ghost type)
            curse: has('curse'),
            
            // Protect count (consecutive uses reduce success)
            protectCount: pokemon.volatiles?.protect ? 1 : 0,
            
            // Trapped (can't switch)
            trapped: has('trapped') || has('partiallytrapped'),
            trappedBy: getData('partiallytrapped', 1),
            
            // Stockpile count
            stockpile: parseInt(getData('stockpile')) || 0,
            
            // Transformed
            transform: has('transform'),
            transformedInto: getData('transform', 1),
            
            // Must recharge (Hyper Beam etc)
            mustrecharge: has('mustrecharge'),
            
            // Flinch
            flinch: has('flinch'),
            
            // Torment (can't use same move twice)
            torment: has('torment'),
            
            // Heal Block
            healblock: has('healblock'),
            healblockTurns: has('healblock') ? (VOLATILE_DURATIONS.healblock) : null,
        };
        
        // Check if any volatiles are active
        const hasVolatiles = Object.values(volatiles).some(v => 
            v === true || (typeof v === 'number' && v > 0) || (typeof v === 'string' && v)
        );
        
        return hasVolatiles ? volatiles : null;
    }
    
    /**
     * Extract side conditions from battle with turn counters
     */
    function extractSideConditions(battle, state) {
        if (!battle.sides) return;
        
        battle.sides.forEach((side, sideIndex) => {
            if (!side) return;
            
            const target = sideIndex === 0 ? state.mySide : state.oppSide;
            
            if (side.sideConditions) {
                for (const [cond, data] of Object.entries(side.sideConditions)) {
                    const condLower = cond.toLowerCase();
                    // data is typically [id, layers/turns, ...]
                    const value = Array.isArray(data) && data.length > 1 ? data[1] : 1;
                    
                    // Hazards
                    if (condLower.includes('stealthrock')) target.stealthRock = true;
                    else if (condLower.includes('spikes') && !condLower.includes('toxic')) {
                        target.spikes = typeof value === 'number' ? value : 1;
                    }
                    else if (condLower.includes('toxicspikes')) {
                        target.toxicSpikes = typeof value === 'number' ? value : 1;
                    }
                    else if (condLower.includes('stickyweb')) target.stickyWeb = true;
                    else if (condLower.includes('steelsurge') || condLower.includes('gmaxsteelsurge')) {
                        target.steelsurge = true;
                    }
                    
                    // Screens (with turn counters)
                    else if (condLower.includes('reflect')) {
                        target.reflect = { active: true, turns: typeof value === 'number' ? value : null };
                    }
                    else if (condLower.includes('lightscreen')) {
                        target.lightScreen = { active: true, turns: typeof value === 'number' ? value : null };
                    }
                    else if (condLower.includes('auroraveil')) {
                        target.auroraVeil = { active: true, turns: typeof value === 'number' ? value : null };
                    }
                    
                    // Speed control
                    else if (condLower.includes('tailwind')) {
                        target.tailwind = { active: true, turns: typeof value === 'number' ? value : null };
                    }
                    
                    // Protection
                    else if (condLower.includes('safeguard')) {
                        target.safeguard = { active: true, turns: typeof value === 'number' ? value : null };
                    }
                    else if (condLower === 'mist') {
                        target.mist = { active: true, turns: typeof value === 'number' ? value : null };
                    }
                    else if (condLower.includes('luckychant')) {
                        target.luckyChant = { active: true, turns: typeof value === 'number' ? value : null };
                    }
                }
            }
            
            // Also check for active doubles support from Pokemon abilities/moves
            // These are typically tracked differently (on the Pokemon or in volatiles)
            if (side.active) {
                side.active.forEach(pokemon => {
                    if (!pokemon) return;
                    const volatiles = pokemon.volatiles || {};
                    
                    if (volatiles.helpinghand) target.helpingHand = true;
                    
                    // Friend Guard, Battery, Power Spot are abilities, check if active
                    const ability = (pokemon.ability || '').toLowerCase();
                    if (ability === 'friendguard') target.friendGuard = true;
                    if (ability === 'battery') target.battery = true;
                    if (ability === 'powerspot') target.powerSpot = true;
                });
            }
        });
    }
    
    /**
     * Parse condition string like "267/267" or "50/100 psn"
     */
    function parseCondition(condition) {
        if (!condition || condition === '0 fnt') {
            return { hp: 0, maxHp: 0, percent: 0, status: 'fnt' };
        }
        
        const parts = condition.split(' ');
        const hpPart = parts[0];
        const status = parts[1] || null;
        
        const hpParts = hpPart.split('/');
        const current = parseInt(hpParts[0]) || 0;
        const max = parseInt(hpParts[1]) || 100;
        const percent = max > 0 ? Math.round(current * 100 / max) : 0;
        
        return { hp: current, maxHp: max, percent, status };
    }
    
    /**
     * Extract level from details string
     */
    function extractLevel(details) {
        const match = details.match(/L(\d+)/);
        return match ? parseInt(match[1]) : 100;
    }
    
    /**
     * Check if a move requires target selection
     */
    function needsTargetSelection(targetType) {
        const needsTarget = ['normal', 'any', 'adjacentFoe', 'adjacentAlly', 'adjacentAllyOrSelf'];
        return needsTarget.includes(targetType);
    }

    // ==================== PLAYER-SPECIFIC TRANSCRIPT FORMATTER ====================

    /**
     * Format battle state into a player-specific prompt
     * Shows full info for own Pokemon, revealed info only for opponent
     */
    function formatTranscriptForPlayer(state) {
        if (!state) return 'ERROR: Could not extract battle state';

        let prompt = `=== TURN ${state.turn} ===\n`;
        prompt += `Format: ${state.format}\n`;
        
        // Field conditions
        const fieldConds = [];
        
        if (state.weather) {
            let weatherStr = `Weather: ${state.weather}`;
            if (state.weatherTurns) weatherStr += ` (${state.weatherTurns}t)`;
            else if (state.weatherSource) weatherStr += ` (${state.weatherSource})`;
            fieldConds.push(weatherStr);
        }
        if (state.terrain) {
            let terrainStr = `Terrain: ${state.terrain}`;
            if (state.terrainTurns) terrainStr += ` (${state.terrainTurns}t)`;
            else if (state.terrainSource) terrainStr += ` (${state.terrainSource})`;
            fieldConds.push(terrainStr);
        }
        
        // Room effects
        if (state.trickRoom && state.trickRoom.active) {
            const tr = state.trickRoom.turns ? `Trick Room (${state.trickRoom.turns}t)` : 'Trick Room';
            fieldConds.push(tr);
        }
        if (state.magicRoom && state.magicRoom.active) {
            const mr = state.magicRoom.turns ? `Magic Room (${state.magicRoom.turns}t)` : 'Magic Room';
            fieldConds.push(mr);
        }
        if (state.wonderRoom && state.wonderRoom.active) {
            const wr = state.wonderRoom.turns ? `Wonder Room (${state.wonderRoom.turns}t)` : 'Wonder Room';
            fieldConds.push(wr);
        }
        if (state.gravity && state.gravity.active) {
            const gr = state.gravity.turns ? `Gravity (${state.gravity.turns}t)` : 'Gravity';
            fieldConds.push(gr);
        }
        
        if (fieldConds.length > 0) {
            prompt += `Field: ${fieldConds.join(' | ')}\n`;
        }
        
        // Side conditions
        prompt += formatSideConditions(state);
        
        // FORCE SWITCH MODE
        if (state.forceSwitch) {
            return formatForceSwitchPrompt(state, prompt);
        }
        
        // NORMAL TURN
        prompt += '\n';
        
        // === YOUR POKEMON (FULL INFO) ===
        prompt += '=== YOUR POKEMON (Full Stats) ===\n';
        state.myActive.forEach(mon => {
            if (mon.fainted) {
                prompt += `SLOT_${mon.slot}: FAINTED\n`;
                return;
            }
            
            const typeStr = mon.types && mon.types.length > 0 ? ` (${mon.types.join('/')})` : '';
            prompt += `SLOT_${mon.slot}: ${mon.species}${typeStr} Lv${mon.level}\n`;
            prompt += `  HP: ${mon.hp}/${mon.maxHp} (${mon.hpPercent}%)`;
            if (mon.status) {
                prompt += ` [${mon.status.toUpperCase()}`;
                if (mon.status === 'slp' && mon.sleepTurns) prompt += ` ${mon.sleepTurns}t`;
                if (mon.status === 'tox' && mon.toxicCounter) prompt += ` x${mon.toxicCounter}`;
                prompt += ']';
            }
            prompt += '\n';
            
            // Full stats with effective speed
            prompt += `  Stats: ATK:${mon.stats.atk} DEF:${mon.stats.def} SPA:${mon.stats.spa} SPD:${mon.stats.spd}`;
            if (mon.effectiveSpeed && mon.effectiveSpeed !== '?') {
                prompt += ` SPE:${mon.effectiveSpeed}`;
                if (mon.speedModifiers && mon.speedModifiers.length > 0) {
                    prompt += ` [${mon.speedModifiers.join(', ')}]`;
                }
            } else {
                prompt += ` SPE:${mon.stats.spe}`;
            }
            prompt += '\n';
            
            // Ability and Item (with choice lock)
            prompt += `  Ability: ${mon.ability} | Item: ${mon.item}`;
            if (mon.choiceLocked && mon.choiceLockedMove) {
                prompt += ` [LOCKED to ${mon.choiceLockedMove}]`;
            }
            prompt += '\n';
            
            // Tera
            if (mon.terastallized) {
                prompt += `  Tera: ${mon.terastallized} (ACTIVE)\n`;
            } else if (mon.canTera) {
                prompt += `  Tera: ${mon.teraType} (available)\n`;
            }
            
            // Boosts
            if (mon.boosts) {
                prompt += `  Boosts: ${formatBoosts(mon.boosts)}\n`;
            }
            
            // Volatiles
            if (mon.volatiles) {
                const volList = formatVolatiles(mon.volatiles);
                if (volList) prompt += `  Volatiles: ${volList}\n`;
            }
            
            // Moves with PP and type
            prompt += '  Moves:\n';
            mon.moves.forEach(move => {
                const moveType = move.type ? ` [${move.type}]` : '';
                let moveStr = `    ${move.index}. ${move.name}${moveType} (${move.pp}/${move.maxpp} PP)`;
                if (move.disabled) moveStr += ' [DISABLED]';
                if (move.choiceLocked) moveStr += ' [LOCKED]';
                if (move.needsTarget) moveStr += ' [needs TARGET]';
                prompt += moveStr + '\n';
            });
            
            if (mon.trapped) prompt += '  ⚠️ TRAPPED\n';
        });
        
        // === OPPONENT (REVEALED INFO ONLY) ===
        prompt += '\n=== OPPONENT (Revealed Info Only) ===\n';
        state.oppActive.forEach(opp => {
            if (opp.fainted) {
                prompt += `${opp.slot}: FAINTED\n`;
                return;
            }
            if (opp.slot === 'BENCH') {
                // Benched Pokemon we've seen
                const typeStr = opp.types && opp.types.length > 0 ? ` (${opp.types.join('/')})` : '';
                prompt += `[BENCH] ${opp.species}${typeStr} Lv${opp.level}`;
                if (opp.fainted) prompt += ' (fainted)';
                prompt += '\n';
                return;
            }
            
            const oppTypeStr = opp.types && opp.types.length > 0 ? ` (${opp.types.join('/')})` : '';
            prompt += `${opp.slot}: ${opp.species}${oppTypeStr} Lv${opp.level}\n`;
            prompt += `  HP: ~${opp.hpPercent}%`;
            if (opp.status) {
                prompt += ` [${opp.status.toUpperCase()}`;
                if (opp.status === 'slp' && opp.sleepTurns) prompt += ` ${opp.sleepTurns}t`;
                if (opp.status === 'tox' && opp.toxicCounter) prompt += ` x${opp.toxicCounter}`;
                prompt += ']';
            }
            prompt += '\n';
            
            // Speed range
            if (opp.speedRange && opp.speedRange.base) {
                prompt += `  Speed Range: ${opp.speedRange.min}-${opp.speedRange.max} (base ${opp.speedRange.base})\n`;
            }
            
            // Ability - revealed or possible
            if (opp.abilityRevealed && opp.ability) {
                prompt += `  Ability: ${opp.ability} (confirmed)\n`;
            } else if (opp.possibleAbilities && opp.possibleAbilities.length > 0) {
                prompt += `  Possible Abilities: ${opp.possibleAbilities.join(', ')}\n`;
            }
            
            // Item - with choice lock detection
            if (opp.itemRevealed) {
                if (opp.item) {
                    prompt += `  Item: ${opp.item}`;
                    if (opp.choiceLocked && opp.choiceLockedMove) {
                        prompt += ` [LOCKED to ${opp.choiceLockedMove}]`;
                    }
                    prompt += ' (confirmed)\n';
                } else if (opp.prevItem) {
                    prompt += `  Item: ${opp.prevItem} (consumed/lost)\n`;
                }
            }
            
            // Revealed moves + last move
            if (opp.revealedMoves && opp.revealedMoves.length > 0) {
                prompt += `  Known Moves: ${opp.revealedMoves.join(', ')}\n`;
            }
            if (opp.lastMove) {
                prompt += `  Last Move: ${opp.lastMove}\n`;
            }
            
            // Boosts
            if (opp.boosts) {
                prompt += `  Boosts: ${formatBoosts(opp.boosts)}\n`;
            }
            
            // Volatiles
            if (opp.volatiles) {
                const volList = formatVolatiles(opp.volatiles);
                if (volList) prompt += `  Volatiles: ${volList}\n`;
            }
            
            // Tera
            if (opp.terastallized) {
                prompt += `  Tera: ${opp.terastallized} (ACTIVE)\n`;
            }
        });
        
        // === BENCH (for SWITCH) ===
        prompt += '\n=== YOUR BENCH (for SWITCH) ===\n';
        state.myTeam.forEach(mon => {
            if (mon.active) return;
            
            const benchTypeStr = mon.types && mon.types.length > 0 ? ` (${mon.types.join('/')})` : '';
            if (mon.fainted) {
                prompt += `  ${mon.index}. ${mon.species}${benchTypeStr} - FAINTED\n`;
            } else {
                prompt += `  ${mon.index}. ${mon.species}${benchTypeStr} Lv${mon.level}\n`;
                prompt += `     HP: ${mon.hp}/${mon.maxHp} (${mon.hpPercent}%)`;
                if (mon.status) prompt += ` [${mon.status.toUpperCase()}]`;
                prompt += '\n';
                prompt += `     Stats: ATK:${mon.stats.atk} DEF:${mon.stats.def} SPA:${mon.stats.spa} SPD:${mon.stats.spd} SPE:${mon.stats.spe}\n`;
                prompt += `     Ability: ${mon.ability} | Item: ${mon.item || 'none'}\n`;
                if (mon.teraType) prompt += `     Tera Type: ${mon.teraType}\n`;
                if (mon.moves && mon.moves.length > 0) {
                    prompt += `     Moves: ${mon.moves.join(', ')}\n`;
                }
            }
        });
        
        // === REVEALED OPPONENT BENCH ===
        const oppBench = state.oppActive.filter(o => o.slot === 'BENCH');
        if (oppBench.length > 0) {
            prompt += '\n=== REVEALED OPPONENT BENCH ===\n';
            oppBench.forEach(opp => {
                const oppBenchTypeStr = opp.types && opp.types.length > 0 ? ` (${opp.types.join('/')})` : '';
                prompt += `  ${opp.species}${oppBenchTypeStr} Lv${opp.level}`;
                if (opp.fainted) prompt += ' (FAINTED)';
                if (opp.hpPercent !== '?' && !opp.fainted) prompt += ` | HP: ~${opp.hpPercent}%`;
                prompt += '\n';
                if (opp.ability) prompt += `    Ability: ${opp.ability} (confirmed)\n`;
                if (opp.item) {
                    prompt += `    Item: ${opp.item} (confirmed)\n`;
                } else if (opp.prevItem) {
                    prompt += `    Item: ${opp.prevItem} (consumed/lost)\n`;
                }
                if (opp.revealedMoves && opp.revealedMoves.length > 0) {
                    prompt += `    Known Moves: ${opp.revealedMoves.join(', ')}\n`;
                }
                if (opp.speedRange && opp.speedRange.base) {
                    prompt += `    Speed Range: ${opp.speedRange.min}-${opp.speedRange.max}\n`;
                }
            });
        }
        
        prompt += '\nChoose actions for both slots:';
        return prompt;
    }
    
    /**
     * Format force switch prompt
     */
    function formatForceSwitchPrompt(state, prompt) {
        prompt += '\n⚠️ FORCED SWITCH - Your Pokemon fainted!\n';
        prompt += `Slots needing replacement: ${state.forceSwitchSlots.join(', ')}\n\n`;
        
        // Opponent info with revealed details
        prompt += '--- OPPONENT (Revealed Info) ---\n';
        state.oppActive.forEach(opp => {
            if (opp.fainted) {
                prompt += `${opp.slot}: FAINTED\n`;
            } else if (opp.slot !== 'BENCH') {
                const oppTypeStr = opp.types && opp.types.length > 0 ? ` (${opp.types.join('/')})` : '';
                prompt += `${opp.slot}: ${opp.species}${oppTypeStr} Lv${opp.level} | HP: ~${opp.hpPercent}%`;
                if (opp.status) prompt += ` [${opp.status.toUpperCase()}]`;
                prompt += '\n';
                if (opp.speedRange && opp.speedRange.base) {
                    prompt += `  Speed Range: ${opp.speedRange.min}-${opp.speedRange.max}\n`;
                }
                if (opp.ability) {
                    prompt += `  Ability: ${opp.ability} (confirmed)\n`;
                }
                if (opp.item) {
                    prompt += `  Item: ${opp.item}`;
                    if (opp.choiceLocked) prompt += ` [LOCKED to ${opp.choiceLockedMove}]`;
                    prompt += ' (confirmed)\n';
                } else if (opp.prevItem) {
                    prompt += `  Item: ${opp.prevItem} (consumed/lost)\n`;
                }
                if (opp.revealedMoves && opp.revealedMoves.length > 0) {
                    prompt += `  Known Moves: ${opp.revealedMoves.join(', ')}\n`;
                }
            }
        });
        
        // Revealed opponent bench
        const oppBench = state.oppActive.filter(o => o.slot === 'BENCH');
        if (oppBench.length > 0) {
            prompt += '\n[Opponent Bench]\n';
            oppBench.forEach(opp => {
                const oppBenchTypeStr = opp.types && opp.types.length > 0 ? ` (${opp.types.join('/')})` : '';
                prompt += `  ${opp.species}${oppBenchTypeStr} Lv${opp.level}`;
                if (opp.fainted) prompt += ' (fainted)';
                prompt += '\n';
                if (opp.ability) prompt += `    Ability: ${opp.ability}\n`;
                if (opp.speedRange) prompt += `    Speed Range: ${opp.speedRange.min}-${opp.speedRange.max}\n`;
            });
        }
        prompt += '\n';
        
        // Current field
        prompt += '--- YOUR FIELD ---\n';
        state.myActive.forEach(mon => {
            if (mon.needsReplacement) {
                prompt += `SLOT_${mon.slot}: ⚠️ NEEDS REPLACEMENT\n`;
            } else if (!mon.fainted) {
                const fieldTypeStr = mon.types && mon.types.length > 0 ? ` (${mon.types.join('/')})` : '';
                prompt += `SLOT_${mon.slot}: ${mon.species}${fieldTypeStr} | HP: ${mon.hpPercent}%\n`;
            }
        });
        prompt += '\n';
        
        // Available replacements with FULL info
        prompt += '--- AVAILABLE REPLACEMENTS ---\n';
        state.myTeam.forEach(mon => {
            if (mon.active) return;
            const repTypeStr = mon.types && mon.types.length > 0 ? ` (${mon.types.join('/')})` : '';
            if (mon.fainted) {
                prompt += `  ${mon.index}. ${mon.species}${repTypeStr} - FAINTED\n`;
            } else {
                prompt += `  ${mon.index}. ${mon.species}${repTypeStr} Lv${mon.level}\n`;
                prompt += `     HP: ${mon.hp}/${mon.maxHp} (${mon.hpPercent}%)`;
                if (mon.status) prompt += ` [${mon.status.toUpperCase()}]`;
                prompt += '\n';
                prompt += `     Stats: ATK:${mon.stats.atk} DEF:${mon.stats.def} SPA:${mon.stats.spa} SPD:${mon.stats.spd} SPE:${mon.stats.spe}\n`;
                prompt += `     Ability: ${mon.ability} | Item: ${mon.item || 'none'}\n`;
                if (mon.teraType) prompt += `     Tera Type: ${mon.teraType}\n`;
                if (mon.moves && mon.moves.length > 0) {
                    prompt += `     Moves: ${mon.moves.join(', ')}\n`;
                }
            }
        });
        prompt += '\n';
        
        prompt += 'Response format:\n';
        state.forceSwitchSlots.forEach(slot => {
            prompt += `SLOT_${slot}: SWITCH <N>\n`;
        });
        state.myActive.forEach(mon => {
            if (!mon.needsReplacement && !mon.fainted) {
                prompt += `SLOT_${mon.slot}: PASS\n`;
            }
        });
        
        return prompt;
    }
    
    /**
     * Format boost display
     */
    function formatBoosts(boosts) {
        if (!boosts) return 'none';
        const parts = [];
        const statNames = { atk: 'Atk', def: 'Def', spa: 'SpA', spd: 'SpD', spe: 'Spe', accuracy: 'Acc', evasion: 'Eva' };
        for (const [stat, val] of Object.entries(boosts)) {
            const sign = val > 0 ? '+' : '';
            parts.push(`${statNames[stat] || stat}:${sign}${val}`);
        }
        return parts.join(' ');
    }
    
    /**
     * Format volatile statuses for display
     */
    function formatVolatiles(volatiles) {
        if (!volatiles) return null;
        
        const parts = [];
        
        // Taunt
        if (volatiles.taunt) {
            parts.push(volatiles.tauntTurns ? `Taunt(${volatiles.tauntTurns}t)` : 'Taunt');
        }
        
        // Encore
        if (volatiles.encore) {
            const encoreStr = volatiles.encoreMove ? `Encore:${volatiles.encoreMove}` : 'Encore';
            parts.push(volatiles.encoreTurns ? `${encoreStr}(${volatiles.encoreTurns}t)` : encoreStr);
        }
        
        // Disable
        if (volatiles.disable) {
            const disableStr = volatiles.disabledMove ? `Disabled:${volatiles.disabledMove}` : 'Disabled';
            parts.push(volatiles.disableTurns ? `${disableStr}(${volatiles.disableTurns}t)` : disableStr);
        }
        
        // Confusion
        if (volatiles.confusion) {
            parts.push(volatiles.confusionTurns ? `Confused(${volatiles.confusionTurns}t)` : 'Confused');
        }
        
        // Yawn
        if (volatiles.yawn) {
            parts.push('Yawn (will sleep next turn!)');
        }
        
        // Perish Song
        if (volatiles.perishsong) {
            parts.push(`Perish(${volatiles.perishCount})`);
        }
        
        // Substitute
        if (volatiles.substitute) parts.push('Substitute');
        
        // Leech Seed
        if (volatiles.leechseed) parts.push('Leech Seed');
        
        // Focus Energy
        if (volatiles.focusenergy) parts.push('Focus Energy');
        
        // Aqua Ring
        if (volatiles.aquaring) parts.push('Aqua Ring');
        
        // Ingrain
        if (volatiles.ingrain) parts.push('Ingrain');
        
        // Magnet Rise
        if (volatiles.magnetrise) {
            parts.push(volatiles.magnetriseTurns ? `Magnet Rise(${volatiles.magnetriseTurns}t)` : 'Magnet Rise');
        }
        
        // Destiny Bond
        if (volatiles.destinybond) parts.push('Destiny Bond!');
        
        // Curse (ghost)
        if (volatiles.curse) parts.push('Cursed');
        
        // Trapped
        if (volatiles.trapped) {
            parts.push(volatiles.trappedBy ? `Trapped(${volatiles.trappedBy})` : 'Trapped');
        }
        
        // Must recharge
        if (volatiles.mustrecharge) parts.push('Must Recharge');
        
        // Torment
        if (volatiles.torment) parts.push('Torment');
        
        // Heal Block
        if (volatiles.healblock) {
            parts.push(volatiles.healblockTurns ? `Heal Block(${volatiles.healblockTurns}t)` : 'Heal Block');
        }
        
        return parts.length > 0 ? parts.join(', ') : null;
    }
    
    /**
     * Format a timed effect with optional turn counter
     */
    function formatTimedEffect(name, effect) {
        if (!effect) return null;
        if (typeof effect === 'boolean') return effect ? name : null;
        if (effect.active) {
            return effect.turns !== null ? `${name} (${effect.turns}t)` : name;
        }
        return null;
    }
    
    /**
     * Format side conditions with turn counters
     */
    function formatSideConditions(state) {
        let prompt = '';
        
        // Helper to collect conditions for a side
        function collectConditions(side) {
            const conds = [];
            
            // Hazards
            if (side.stealthRock) conds.push('Stealth Rock');
            if (side.spikes) conds.push(`Spikes x${side.spikes}`);
            if (side.toxicSpikes) conds.push(`Toxic Spikes x${side.toxicSpikes}`);
            if (side.stickyWeb) conds.push('Sticky Web');
            if (side.steelsurge) conds.push('G-Max Steelsurge');
            
            // Screens with turn counters
            const reflect = formatTimedEffect('Reflect', side.reflect);
            if (reflect) conds.push(reflect);
            const lightScreen = formatTimedEffect('Light Screen', side.lightScreen);
            if (lightScreen) conds.push(lightScreen);
            const auroraVeil = formatTimedEffect('Aurora Veil', side.auroraVeil);
            if (auroraVeil) conds.push(auroraVeil);
            
            // Speed control
            const tailwind = formatTimedEffect('Tailwind', side.tailwind);
            if (tailwind) conds.push(tailwind);
            
            // Protection
            const safeguard = formatTimedEffect('Safeguard', side.safeguard);
            if (safeguard) conds.push(safeguard);
            const mist = formatTimedEffect('Mist', side.mist);
            if (mist) conds.push(mist);
            const luckyChant = formatTimedEffect('Lucky Chant', side.luckyChant);
            if (luckyChant) conds.push(luckyChant);
            
            // Doubles support
            if (side.helpingHand) conds.push('Helping Hand (+50% dmg)');
            if (side.friendGuard) conds.push('Friend Guard (-25% dmg taken)');
            if (side.battery) conds.push('Battery (+30% SpA)');
            if (side.powerSpot) conds.push('Power Spot (+30% dmg)');
            
            return conds;
        }
        
        // My side
        const myConds = collectConditions(state.mySide);
        if (myConds.length > 0) {
            prompt += `Your Side: ${myConds.join(', ')}\n`;
        }
        
        // Opponent side
        const oppConds = collectConditions(state.oppSide);
        if (oppConds.length > 0) {
            prompt += `Opponent Side: ${oppConds.join(', ')}\n`;
        }
        
        return prompt;
    }

    // ==================== RANDOM AI ====================

    function generateRandomActions(state) {
        const actions = { slotA: null, slotB: null };
        const usedSwitches = new Set();
        
        if (state.forceSwitch) {
            state.myActive.forEach((mon, idx) => {
                const slotKey = idx === 0 ? 'slotA' : 'slotB';
                
                if (mon.needsReplacement) {
                    const availableSwitches = state.myTeam.filter(p => 
                        !p.active && !p.fainted && !usedSwitches.has(p.index)
                    );
                    
                    if (availableSwitches.length > 0) {
                        const switchTo = availableSwitches[Math.floor(Math.random() * availableSwitches.length)];
                        actions[slotKey] = { type: 'switch', index: switchTo.index };
                        usedSwitches.add(switchTo.index);
                    } else {
                        actions[slotKey] = { type: 'pass' };
                    }
                } else {
                    actions[slotKey] = { type: 'pass' };
                }
            });
            return actions;
        }
        
        state.myActive.forEach((mon, idx) => {
            const slotKey = idx === 0 ? 'slotA' : 'slotB';
            
            if (mon.fainted) {
                actions[slotKey] = { type: 'pass' };
                return;
            }
            
            const useMove = Math.random() < 0.8;
            
            if (useMove && mon.moves && mon.moves.length > 0) {
                const enabledMoves = mon.moves.filter(m => !m.disabled);
                if (enabledMoves.length > 0) {
                    const move = enabledMoves[Math.floor(Math.random() * enabledMoves.length)];
                    const action = { type: 'move', index: move.index };
                    if (move.needsTarget) {
                        action.target = Math.random() < 0.5 ? 1 : 2;
                    }
                    actions[slotKey] = action;
                    return;
                }
            }
            
            const availableSwitches = state.myTeam.filter(p => 
                !p.active && !p.fainted && !usedSwitches.has(p.index)
            );
            if (availableSwitches.length > 0 && !mon.trapped) {
                const switchTo = availableSwitches[Math.floor(Math.random() * availableSwitches.length)];
                actions[slotKey] = { type: 'switch', index: switchTo.index };
                usedSwitches.add(switchTo.index);
            } else {
                actions[slotKey] = { type: 'move', index: 1, target: 1 };
            }
        });
        
        return actions;
    }

    // ==================== LLM COMMUNICATION ====================

    async function callLLM(providerKey, modelName, userPrompt, playerNum) {
        const provider = PROVIDERS[providerKey];
        if (!provider) {
            throw new Error(`Unknown provider: ${providerKey}`);
        }

        const headers = { 'Content-Type': 'application/json' };
        
        if (!provider.local) {
            const apiKey = localStorage.getItem(`${providerKey}ApiKey`);
            if (!apiKey) {
                const newKey = prompt(`Enter API Key for ${providerKey}:`);
                if (!newKey) throw new Error('API key required');
                localStorage.setItem(`${providerKey}ApiKey`, newKey);
            }
            
            if (providerKey === 'openai' || providerKey === 'xai') {
                headers['Authorization'] = `Bearer ${localStorage.getItem(`${providerKey}ApiKey`)}`;
            } else if (providerKey === 'anthropic') {
                headers['x-api-key'] = localStorage.getItem(`${providerKey}ApiKey`);
                headers['anthropic-version'] = '2023-06-01';
            }
        }

        const body = provider.formatRequest(modelName, SYSTEM_PROMPT, userPrompt);
        
        log(`Calling ${providerKey}:${modelName}...`, 'info', playerNum);

        const response = await fetch(provider.endpoint, {
            method: 'POST',
            headers,
            body: JSON.stringify(body)
        });

        if (!response.ok) {
            const error = await response.text();
            throw new Error(`API error: ${response.status} - ${error}`);
        }

        const data = await response.json();
        return provider.parseResponse(data);
    }

    // ==================== ACTION PARSING ====================

    function parseActions(response) {
        const actions = { slotA: null, slotB: null };
        const lines = response.trim().split('\n');

        for (const line of lines) {
            const upperLine = line.toUpperCase().trim();
            let slotMatch = upperLine.match(/^SLOT[_\s]?([AB]):\s*(.+)$/);
            if (!slotMatch) continue;

            const slot = slotMatch[1];
            const actionStr = slotMatch[2].trim();
            
            const action = parseActionString(actionStr);
            if (slot === 'A') actions.slotA = action;
            if (slot === 'B') actions.slotB = action;
        }

        return actions;
    }

    function parseActionString(str) {
        str = str.toUpperCase().trim();
        
        if (str === 'PASS' || str.includes('PASS')) return { type: 'pass' };

        // Try to extract switch
        const switchMatch = str.match(/SWITCH\s*(\d+)/);
        if (switchMatch) return { type: 'switch', index: parseInt(switchMatch[1]) };

        // Try various move formats
        // Format 1: MOVE 2 TARGET +1 TERA
        // Format 2: MOVE 2 +1
        // Format 3: MOVE:2 TARGET:+1
        // Format 4: M2 T+1
        
        let moveNum = null;
        let target = null;
        let tera = str.includes('TERA');
        
        // Extract move number
        const movePatterns = [
            /MOVE\s*[:=]?\s*(\d+)/,    // MOVE 2, MOVE:2, MOVE=2
            /M(\d+)/,                   // M2
            /^(\d+)/,                   // Just the number at start
        ];
        
        for (const pattern of movePatterns) {
            const match = str.match(pattern);
            if (match) {
                moveNum = parseInt(match[1]);
                break;
            }
        }
        
        // Extract target
        const targetPatterns = [
            /TARGET\s*[:=]?\s*([+-]?\d+)/,  // TARGET +1, TARGET:+1
            /T([+-]?\d+)/,                   // T+1
            /\s([+-]\d+)(?:\s|$)/,           // +1 or -2 anywhere
        ];
        
        for (const pattern of targetPatterns) {
            const match = str.match(pattern);
            if (match) {
                target = parseInt(match[1]);
                break;
            }
        }
        
        if (moveNum !== null && moveNum >= 1 && moveNum <= 4) {
            return {
                type: 'move',
                index: moveNum,
                target: target,
                tera: tera
            };
        }

        log(`Could not parse action: ${str}`, 'error');
        return null;
    }

    // ==================== ACTION EXECUTION ====================

    async function executeActions(battleRoom, actions, playerNum, state) {
        // Build the /choose command directly instead of clicking buttons
        // This is much more reliable than DOM manipulation
        const choices = [];
        
        // Get move data to check targeting
        const slotAMoves = state?.myActive?.[0]?.moves || [];
        const slotBMoves = state?.myActive?.[1]?.moves || [];
        
        if (actions.slotA && actions.slotA.type !== 'pass') {
            log(`Slot A: ${JSON.stringify(actions.slotA)}`, 'action', playerNum);
            choices.push(formatChoice(actions.slotA, slotAMoves));
        }

        if (actions.slotB && actions.slotB.type !== 'pass') {
            log(`Slot B: ${JSON.stringify(actions.slotB)}`, 'action', playerNum);
            choices.push(formatChoice(actions.slotB, slotBMoves));
        }
        
        if (choices.length > 0) {
            const choiceStr = choices.join(',');
            log(`Sending: /choose ${choiceStr}`, 'action', playerNum);
            
            if (typeof app !== 'undefined' && app.send) {
                // Use app.send with room parameter - this sends "roomid|message" format
                app.send('/choose ' + choiceStr, battleRoom.id);
                log('Command sent successfully', 'success', playerNum);
            } else {
                log('app.send not available', 'error', playerNum);
            }
        }
    }

    function formatChoice(action, moves) {
        if (action.type === 'move') {
            let choice = `move ${action.index}`;
            // Only add target if the move allows targeting (not self/all targeting moves)
            if (action.target !== undefined && action.target !== null) {
                // Check if move allows targeting
                const moveData = moves?.[action.index - 1]; // moves are 1-indexed in actions
                const targetType = moveData?.target || 'normal';
                // Self-targeting and spread moves don't take targets
                const noTargetMoves = ['self', 'all', 'allySide', 'foeSide', 'allAdjacent', 'allAdjacentFoes'];
                if (!noTargetMoves.includes(targetType)) {
                    choice += ` ${action.target}`;
                }
            }
            if (action.tera) {
                choice += ' terastallize';
            }
            return choice;
        } else if (action.type === 'switch') {
            return `switch ${action.index}`;
        } else if (action.type === 'pass') {
            return 'pass';
        }
        return 'default';
    }

    // Legacy function kept for compatibility but not used
    async function executeAction(battleRoom, $room, action, slotIndex) {
        // This function is no longer used - we send /choose directly
    }

    function sleep(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

    // ==================== DEBUG: BUTTON NUMBERING ====================

    function addButtonIndices(battleRoom) {
        if (!DEBUG) return;
        
        const $room = $(battleRoom.el);
        
        $room.find('button[name=chooseMove]').each(function() {
            const $btn = $(this);
            const val = $btn.attr('value');
            if (!$btn.find('.llm-index').length) {
                $btn.prepend(`<span class="llm-index" style="position:absolute;top:0;left:0;background:#f00;color:#fff;font-size:10px;padding:1px 3px;border-radius:3px;z-index:100;">M${val}</span>`);
                $btn.css('position', 'relative');
            }
        });

        $room.find('button[name=chooseSwitch]').each(function() {
            const $btn = $(this);
            const val = parseInt($btn.attr('value')) + 1;
            if (!$btn.find('.llm-index').length) {
                $btn.prepend(`<span class="llm-index" style="position:absolute;top:0;left:0;background:#00f;color:#fff;font-size:10px;padding:1px 3px;border-radius:3px;z-index:100;">S${val}</span>`);
                $btn.css('position', 'relative');
            }
        });

        $room.find('button[name=chooseMoveTarget]').each(function() {
            const $btn = $(this);
            const val = $btn.attr('value');
            const prefix = parseInt(val) > 0 ? '+' : '';
            if (!$btn.find('.llm-index').length) {
                $btn.prepend(`<span class="llm-index" style="position:absolute;top:0;left:0;background:#0a0;color:#fff;font-size:10px;padding:1px 3px;border-radius:3px;z-index:100;">T${prefix}${val}</span>`);
                $btn.css('position', 'relative');
            }
        });
    }

    // ==================== MAIN LLM TURN HANDLER ====================

    let processingTurn = { 1: false, 2: false };

    async function handleLLMTurn(playerNum, battleRoom, playerType) {
        if (processingTurn[playerNum]) return;
        processingTurn[playerNum] = true;
        
        log(`Turn triggered`, 'info', playerNum);
        addButtonIndices(battleRoom);

        // Extract state with player number for perspective
        const state = extractBattleState(battleRoom, playerNum);
        if (!state) {
            log('Could not extract battle state', 'error', playerNum);
            updateParentTranscript(playerNum, { turn: '?', error: 'Could not extract battle state' });
            processingTurn[playerNum] = false;
            return;
        }

        const transcriptData = { turn: state.turn };

        try {
            let actions;
            // Use player-specific transcript formatter
            let userPrompt = formatTranscriptForPlayer(state);
            transcriptData.prompt = userPrompt;
            
            if (playerType === 'random') {
                log('Using Random AI', 'info', playerNum);
                actions = generateRandomActions(state);
                transcriptData.response = `[RANDOM AI]\nSLOT_A: ${JSON.stringify(actions.slotA)}\nSLOT_B: ${JSON.stringify(actions.slotB)}`;
            } else if (playerType === 'local') {
                // Browser-based local model using transformers.js
                showThinkingIndicator(battleRoom, true);
                log('Using local browser model (SmolLM-135M)...', 'info', playerNum);
                
                try {
                    const response = await callLocalLLM(userPrompt);
                    transcriptData.response = response;
                    actions = parseActions(response);
                } finally {
                    showThinkingIndicator(battleRoom, false);
                }
            } else {
                // Parse provider:model - handle colons in model names (e.g., ollama:qwen2.5:0.5b)
                const colonIndex = playerType.indexOf(':');
                const providerKey = playerType.substring(0, colonIndex);
                const modelName = playerType.substring(colonIndex + 1);
                showThinkingIndicator(battleRoom, true);
                log(`Calling ${providerKey}:${modelName}...`, 'info', playerNum);

                try {
                    const response = await callLLM(providerKey, modelName, userPrompt, playerNum);
                    transcriptData.response = response;
                    actions = parseActions(response);
                } finally {
                    showThinkingIndicator(battleRoom, false);
                }
            }

            transcriptData.actions = actions;
            log(`Actions: A=${actions.slotA ? actions.slotA.type : 'null'}, B=${actions.slotB ? actions.slotB.type : 'null'}`, 'action', playerNum);

            updateParentTranscript(playerNum, transcriptData);
            await executeActions(battleRoom, actions, playerNum, state);
            log('Actions executed', 'success', playerNum);
            
        } catch (error) {
            log(`Error: ${error.message}`, 'error', playerNum);
            transcriptData.error = error.message;
            updateParentTranscript(playerNum, transcriptData);
        } finally {
            processingTurn[playerNum] = false;
        }
    }

    function showThinkingIndicator(battleRoom, show) {
        const $room = $(battleRoom.el);
        let $indicator = $room.find('.llm-thinking');
        
        if (show) {
            if (!$indicator.length) {
                $indicator = $('<div class="llm-thinking" style="position:absolute;top:10px;right:10px;background:rgba(0,0,0,0.8);color:#fff;padding:8px 15px;border-radius:5px;z-index:1000;font-size:14px;"><i class="fa fa-spinner fa-spin"></i> LLM thinking...</div>');
                $room.find('.battle').append($indicator);
            }
            $indicator.show();
        } else {
            $indicator.hide();
        }
    }

    // ==================== TURN DETECTION ====================

    // Simplified: each iframe just stores its own LLM type
    let myLLMType = null;

    window.setLLMType = function(playerType) {
        myLLMType = playerType;
        console.warn('[LLM] This client LLM type set to:', playerType);
        
        // Immediately check for pending turns in any active battle room
        if (typeof app !== 'undefined' && app.rooms) {
            for (var roomid in app.rooms) {
                if (roomid.startsWith('battle-')) {
                    const room = app.rooms[roomid];
                    if (room && room.battle && room.battle.mySide && room.request) {
                        const myPlayerNum = room.battle.mySide.id === room.battle.p1.id ? 1 : 2;
                        log(`Found pending turn in ${roomid}, triggering LLM`, 'info', myPlayerNum);
                        setTimeout(() => {
                            handleLLMTurn(myPlayerNum, room, playerType);
                        }, 500);
                    }
                }
            }
        }
    };

    // Legacy function for compatibility
    window.startLLMPlayer = function(playerNum, playerType) {
        window.setLLMType(playerType);
    };

    window.stopLLMPlayer = function(playerNum) {
        log(`Player set to Human`, 'info', playerNum);
        myLLMType = null;
    };

    window.checkLLMTurn = function(battleRoom, playerNum) {
        if (!myLLMType || myLLMType === 'human') return;
        
        setTimeout(() => {
            handleLLMTurn(playerNum, battleRoom, myLLMType);
        }, 1000);
    };

    // ==================== EXPORTS ====================

    window.LLMHarness = {
        extractBattleState,
        formatTranscriptForPlayer,
        parseActions,
        executeActions,
        handleLLMTurn,
        addButtonIndices,
        generateRandomActions,
        calculateSpeedRange,
        getBaseStats,
        getPossibleAbilities,
        getMyLLMType: () => myLLMType,
        DEBUG
    };

    console.warn('[LLM Harness v2] Loaded with enhanced state extraction');
})();
