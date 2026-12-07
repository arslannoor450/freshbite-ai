import { useEffect, useRef, useState } from 'react'
import './App.css'

const API = 'http://127.0.0.1:8000/api/v1'

type Ingredient = {
  name: string
  confidence: number
}

type Freshness = {
  condition: string
  confidence: number
  class_probabilities: Record<string, number>
  model: string
  assessment_type: string
  heatmap_url?: string
  explanation?: string
  condition_explanation?: string
  safety_notice: string
}

type Recipe = {
  recipe_name: string
  ingredients: string[]
  preparation_steps: string[]
}

type RecipeSubstitution = {
  original_ingredient: string
  replacement_ingredient: string
  reason: string
}

type RecipeAdaptation = {
  original_recipe: Recipe
  adapted_recipe: Recipe
  substitutions: RecipeSubstitution[]
  detected_allergens: string[]
  model: string
  allergy_check: string
  preservation_note: string
  safety_notice: string
}

function App() {
  const [ingredientFile, setIngredientFile] = useState<File | null>(null)
  const [ingredientPreview, setIngredientPreview] = useState('')
  const [freshnessFile, setFreshnessFile] = useState<File | null>(null)
  const [freshnessPreview, setFreshnessPreview] = useState('')
  const [ingredients, setIngredients] = useState<Ingredient[]>([])
  const [freshness, setFreshness] = useState<Freshness | null>(null)
  const [recipeName, setRecipeName] = useState('')
  const [originalRecipe, setOriginalRecipe] = useState<Recipe | null>(null)
  const [recipeModel, setRecipeModel] = useState('')
  const [selectedIngredients, setSelectedIngredients] = useState<string[]>([])
  const [adaptation, setAdaptation] = useState<RecipeAdaptation | null>(null)
  const [activeTab, setActiveTab] = useState('overview')
  const [loading, setLoading] = useState('')
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const [activeCamera, setActiveCamera] = useState<'ingredients' | 'freshness' | ''>('')
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const cameraStreamRef = useRef<MediaStream | null>(null)

  useEffect(() => {
    return () => {
      if (ingredientPreview) URL.revokeObjectURL(ingredientPreview)
      if (freshnessPreview) URL.revokeObjectURL(freshnessPreview)
    }
  }, [ingredientPreview, freshnessPreview])

  useEffect(() => {
    if (!activeCamera) return

    let cancelled = false
    let stream: MediaStream | null = null

    async function startCamera() {
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error('Camera access is unavailable. Use localhost or HTTPS.')
        }

        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
        })

        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop())
          return
        }

        cameraStreamRef.current = stream

        if (videoRef.current) {
          videoRef.current.srcObject = stream
          await videoRef.current.play()
        }
      } catch {
        if (!cancelled) {
          setError('Could not open the camera. Check browser permission and ensure no other application is using it.')
          setActiveCamera('')
        }
      }
    }

    void startCamera()

    return () => {
      cancelled = true
      stream?.getTracks().forEach((track) => track.stop())
      if (cameraStreamRef.current === stream) {
        cameraStreamRef.current = null
      }
    }
  }, [activeCamera])

  function openCamera(target: 'ingredients' | 'freshness') {
    setError('')
    setActiveCamera(target)
  }

  function captureCameraPhoto() {
    const video = videoRef.current

    if (!video || !video.videoWidth || !video.videoHeight) {
      setError('The camera is not ready yet. Please wait a moment.')
      return
    }

    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight

    const context = canvas.getContext('2d')
    if (!context) {
      setError('Could not capture the camera image.')
      return
    }

    context.drawImage(video, 0, 0, canvas.width, canvas.height)

    canvas.toBlob((blob) => {
      if (!blob) {
        setError('Could not create the captured image. Please try again.')
        return
      }

      const file = new File([blob], `freshbite-${activeCamera}-${Date.now()}.jpg`, {
        type: 'image/jpeg',
      })

      if (activeCamera === 'ingredients') {
        selectIngredientFile(file)
      } else if (activeCamera === 'freshness') {
        selectFreshnessFile(file)
      }

      setActiveCamera('')
    }, 'image/jpeg', 0.92)
  }

  function navigate(tab: string) {
    setActiveTab(tab)
    setError('')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  function isValidImage(nextFile: File): boolean {
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(nextFile.type)) {
      setError('Choose a JPEG, PNG, or WEBP image.')
      return false
    }

    if (nextFile.size > 10 * 1024 * 1024) {
      setError('The image must be smaller than 10 MB.')
      return false
    }

    return true
  }

  function selectIngredientFile(nextFile?: File) {
    if (!nextFile || !isValidImage(nextFile)) return

    setIngredientFile(nextFile)
    setIngredientPreview(URL.createObjectURL(nextFile))
    setIngredients([])
    setError('')
  }

  function selectFreshnessFile(nextFile?: File) {
    if (!nextFile || !isValidImage(nextFile)) return

    setFreshnessFile(nextFile)
    setFreshnessPreview(URL.createObjectURL(nextFile))
    setFreshness(null)
    setError('')
  }

  async function recognizeIngredients() {
    if (!ingredientFile) {
      setError('Upload a food photo before starting detection.')
      return
    }

    setLoading('ingredients')
    setError('')
    setIngredients([])

    try {
      const body = new FormData()
      body.append('file', ingredientFile)

      const response = await fetch(`${API}/ingredients/analyze-image`, {
        method: 'POST',
        body,
      })
      const data = await response.json()

      if (!response.ok) {
        throw new Error(typeof data.detail === 'string' ? data.detail : 'Ingredient recognition failed.')
      }

      const found: Ingredient[] = data.ingredients || []
      setIngredients(found)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not connect to FreshBite AI.')
    } finally {
      setLoading('')
    }
  }

  async function assessFreshness() {
    if (!freshnessFile) {
      setError('Upload a produce photo before checking freshness.')
      return
    }

    setLoading('freshness')
    setError('')

    try {
      const body = new FormData()
      body.append('file', freshnessFile)

      const response = await fetch(`${API}/ingredients/analyze-freshness`, {
        method: 'POST',
        body,
      })
      const data = await response.json()

      if (!response.ok) {
        throw new Error(typeof data.detail === 'string' ? data.detail : 'Freshness assessment failed.')
      }

      setFreshness(data.freshness)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not connect to FreshBite AI.')
    } finally {
      setLoading('')
    }
  }

  async function analyzeRecipe() {
    const trimmedName = recipeName.trim()
    if (trimmedName.length < 2) {
      setError('Enter a recipe name with at least two characters.')
      return
    }

    setLoading('recipe-analysis')
    setError('')
    setOriginalRecipe(null)
    setRecipeModel('')
    setSelectedIngredients([])
    setAdaptation(null)

    try {
      const response = await fetch(`${API}/recipes/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ recipe_name: trimmedName }),
      })
      const data = await response.json()

      if (!response.ok) {
        const detail = data.detail
        throw new Error(
          typeof detail === 'string'
            ? detail
            : detail?.message || 'Could not generate this recipe.',
        )
      }

      setOriginalRecipe(data.recipe)
      setRecipeModel(data.model || 'AI recipe generation')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not generate this recipe.')
    } finally {
      setLoading('')
    }
  }

  async function adaptRecipe() {
    if (!originalRecipe) {
      setError('Generate a recipe before selecting ingredients.')
      return
    }

    if (!selectedIngredients.length) {
      setError('Select at least one ingredient from the generated recipe.')
      return
    }

    setLoading('recipe')
    setError('')
    setAdaptation(null)

    try {
      const response = await fetch(`${API}/recipes/adapt`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          recipe: originalRecipe,
          selected_ingredients: selectedIngredients,
        }),
      })
      const data = await response.json()

      if (!response.ok) {
        const detail = data.detail
        throw new Error(
          typeof detail === 'string'
            ? detail
            : detail?.message || 'Recipe adaptation failed.',
        )
      }

      setAdaptation(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not adapt this recipe.')
    } finally {
      setLoading('')
    }
  }

  function toggleIngredient(value: string) {
    setSelectedIngredients((current) => current.includes(value)
      ? current.filter((item) => item !== value)
      : [...current, value])
    setAdaptation(null)
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#top" onClick={() => setActiveTab('overview')}>
          <span className="brand-symbol">f</span>
          <span>freshbite<span className="brand-ai">.ai</span></span>
        </a>

        <nav className="side-nav" aria-label="Workspace navigation">
          <button className={activeTab === 'overview' ? 'side-link active' : 'side-link'} onClick={() => navigate('overview')}>
            <span className="side-icon">⌂</span> Overview
          </button>
          <button className={activeTab === 'scan' ? 'side-link active' : 'side-link'} onClick={() => navigate('scan')}>
            <span className="side-icon">⌕</span> Ingredient scan
          </button>
          <button className={activeTab === 'freshness' ? 'side-link active' : 'side-link'} onClick={() => navigate('freshness')}>
            <span className="side-icon">◉</span> Food Detective
          </button>
          <button className={activeTab === 'recipes' ? 'side-link active' : 'side-link'} onClick={() => navigate('recipes')}>
            <span className="side-icon">♨</span> Recipe studio
          </button>
        </nav>

      </aside>

      <main className="main-area" id="top">
        <header className="topbar">
          <h1>FreshBite AI</h1>
        </header>

        <div className="content">
          {activeTab === 'overview' && (
            <section className="overview-view">
              <section className="welcome-row">
                <div>
                  <p className="eyebrow">YOUR SMART KITCHEN ASSISTANT</p>
                  <h2>Make every ingredient <em>count.</em></h2>
                  <p className="welcome-copy">
                    Scan ingredients, check produce freshness, and adapt recipes.
                  </p>
                </div>
                <div className="welcome-art" aria-hidden="true">
                  <span className="art-leaf leaf-one">✳</span>
                  <span className="art-leaf leaf-two">✦</span>
                  <div className="art-circle"><span>f.</span></div>
                </div>
              </section>

              <section className="stats-grid" aria-label="Workspace overview">
                <article className="stat-card">
                  <span className="stat-icon green">⌕</span>
                  <div>
                    <span className="stat-label">INGREDIENTS FOUND</span>
                    <strong>{ingredients.length}</strong>
                    <small>{ingredients.length ? 'Latest scan' : 'No scan yet'}</small>
                  </div>
                </article>
                <article className="stat-card">
                  <span className="stat-icon orange">◉</span>
                  <div>
                    <span className="stat-label">FRESHNESS CHECK</span>
                    <strong>{freshness ? freshness.condition : '—'}</strong>
                    <small>{freshness ? 'Visual assessment' : 'No assessment yet'}</small>
                  </div>
                </article>
                <article className="stat-card">
                  <span className="stat-icon purple">♨</span>
                  <div>
                    <span className="stat-label">RECIPE ADAPTATION</span>
                    <strong>{adaptation ? 'Ready' : '—'}</strong>
                    <small>{adaptation ? 'Adapted recipe created' : 'No adaptation yet'}</small>
                  </div>
                </article>
              </section>

              <div className="overview-actions">
                <button className="overview-action" onClick={() => navigate('scan')}>
                  <span>⌕</span>
                  <strong>Ingredient recognition</strong>
                  <small>Identify food from a photo</small>
                  <b>Open feature →</b>
                </button>
                <button className="overview-action" onClick={() => navigate('freshness')}>
                  <span>◉</span>
                  <strong>Food Detective</strong>
                  <small>Estimate produce freshness</small>
                  <b>Open feature →</b>
                </button>
                <button className="overview-action" onClick={() => navigate('recipes')}>
                  <span>♨</span>
                  <strong>Recipe adaptation</strong>
                  <small>Replace ingredients in any dish</small>
                  <b>Open feature →</b>
                </button>
              </div>
            </section>
          )}

          {error && (
            <div className="error-banner" role="alert">
              <span>!</span><p>{error}</p>
              <button onClick={() => setError('')} aria-label="Dismiss error">×</button>
            </div>
          )}

          {activeCamera && (
            <div className="camera-modal" role="dialog" aria-modal="true" aria-label="Camera capture">
              <div className="camera-dialog">
                <div className="camera-dialog-heading">
                  <div>
                    <span className="mini-kicker">LIVE CAMERA</span>
                    <h3>{activeCamera === 'ingredients' ? 'Capture ingredient photo' : 'Capture freshness photo'}</h3>
                  </div>
                  <button className="camera-close" type="button" onClick={() => setActiveCamera('')} aria-label="Close camera">×</button>
                </div>
                <video ref={videoRef} className="camera-video" autoPlay playsInline muted />
                <p className="camera-hint">Position your food in the frame, then capture the photo.</p>
                <div className="camera-dialog-actions">
                  <button className="button button-light" type="button" onClick={() => setActiveCamera('')}>Cancel</button>
                  <button className="button button-primary" type="button" onClick={captureCameraPhoto}>Capture photo</button>
                </div>
              </div>
            </div>
          )}

          {activeTab === 'scan' && (
          <section className="section-block" id="scan">
            <div className="section-title">
              <div><span className="section-kicker"></span><h2>Scan your ingredients</h2><p>Upload a photo and let AI identify the food in it.</p></div>
              <span className="section-count"></span>
            </div>

            <div className="scan-layout">
              <div className="panel upload-panel">
                <div
                  className={`upload-zone ${dragging ? 'dragging' : ''} ${ingredientPreview ? 'has-image' : ''} ${loading === 'ingredients' ? 'is-scanning' : ''}`}
                  onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(event) => { event.preventDefault(); setDragging(false); selectIngredientFile(event.dataTransfer.files[0]) }}
                >
                  <input className="file-input" id="ingredient-file" type="file" accept="image/jpeg,image/png,image/webp" onChange={(event) => { selectIngredientFile(event.target.files?.[0]); event.target.value = '' }} />
                  {ingredientPreview ? (
                    <>
                      <img className="upload-preview" src={ingredientPreview} alt="Selected food for ingredient analysis" />
                      {loading === 'ingredients' && (
                        <div className="scan-overlay" aria-live="polite">
                          <div className="scan-frame"><i /><i /><i /><i /></div>
                          <div className="scan-line" />
                          <div className="scan-status">
                            <span className="scan-orbit"><i /></span>
                            <strong>AI is looking closer</strong>
                            <small>Analyzing visual ingredients…</small>
                          </div>
                        </div>
                      )}
                      <div className="image-caption"><span className="image-ready"><i /> IMAGE READY</span><strong>{ingredientFile?.name}</strong></div>
                    </>
                  ) : (
                    <label className="upload-empty" htmlFor="ingredient-file">
                      <span className="upload-symbol">↑</span>
                      <strong>Drop your food photo here</strong>
                      <span>or click to browse your device</span>
                      <small>JPG, PNG or WEBP · Maximum 10 MB</small>
                    </label>
                  )}
                </div>
                <div className="upload-actions">
                  <label className="button button-light" htmlFor="ingredient-file">Upload image</label>
                  <button className="button button-light" type="button" onClick={() => openCamera('ingredients')}>Capture photo</button>
                  <button className="button button-primary" onClick={recognizeIngredients} disabled={!ingredientFile || Boolean(loading)}>
                    {loading === 'ingredients' ? <><span className="spinner" /> Scanning image…</> : <> <span>✦</span> Detect ingredients</>}
                  </button>
                </div>
                <p className="panel-footnote">For best results, use a clear photo with good lighting and visible ingredients.</p>
              </div>

              <div className="panel results-panel">
                <div className="panel-heading"><div><span className="mini-kicker">AI ANALYSIS</span><h3>Detected ingredients</h3></div><span className="result-badge">{ingredients.length ? `${ingredients.length} FOUND` : 'WAITING'}</span></div>
                {loading === 'ingredients' ? (
                  <div className="detection-loading" aria-live="polite">
                    <div className="loader-visual"><div className="loader-ring ring-a" /><div className="loader-ring ring-b" /><span>✳</span></div>
                    <strong>Finding your ingredients</strong>
                    <p>Our vision model is examining the image.</p>
                    <div className="loading-steps"><span className="step-active"><i /> Reading image</span><span><i /> Identifying food</span><span><i /> Preparing results</span></div>
                  </div>
                ) : ingredients.length ? (
                  <div className="ingredient-results">
                    <div className="success-line"><span>✓</span> Analysis complete</div>
                    <div className="ingredient-list">
                      {ingredients.map((item) => (
                        <div className="ingredient-row" key={item.name}>
                          <span className="ingredient-check">✓</span><strong>{item.name}</strong>
                          <div className="confidence-track"><i style={{ width: `${Math.max(0, Math.min(100, item.confidence * 100))}%` }} /></div>
                          <b>{(item.confidence * 100).toFixed(1)}%</b>
                        </div>
                      ))}
                    </div>
                    <p className="result-note">Predictions are model estimates. Review the list before using it in a recipe.</p>
                    <button className="subtle-link" onClick={() => navigate('recipes')}>Use ingredients in Recipe Studio →</button>
                  </div>
                ) : (
                  <div className="empty-results">
                    <div className="empty-scan-icon">⌕</div>
                    <strong>Your results will appear here</strong>
                    <p>Upload a photo, then select Detect ingredients to begin.</p>
                    <div className="result-placeholder"><span /><span /><span /></div>
                  </div>
                )}
              </div>
            </div>
          </section>
          )}

          {activeTab === 'freshness' && (
          <section className="section-block" id="freshness">
            <div className="section-title">
              <div><span className="section-kicker"></span><h2>Food Detective</h2><p>Understand the visual patterns behind each freshness prediction.</p></div>
              <span className="section-count"></span>
            </div>
            <div className="freshness-layout">
              <div className="panel freshness-form">
                <div className="freshness-image-picker">
                  <strong>Freshness photo</strong>
                  {freshnessPreview ? (
                    <div className="freshness-image-preview">
                      <img src={freshnessPreview} alt="Selected produce for freshness assessment" />
                      <span>{freshnessFile?.name}</span>
                    </div>
                  ) : (
                    <p>Upload or capture a photo of the produce you want to check.</p>
                  )}
                  <div className="freshness-image-actions">
                    <input className="file-input" id="freshness-file" type="file" accept="image/jpeg,image/png,image/webp" onChange={(event) => { selectFreshnessFile(event.target.files?.[0]); event.target.value = '' }} />
                    <label className="button button-light" htmlFor="freshness-file">Upload image</label>
                    <button className="button button-light" type="button" onClick={() => openCamera('freshness')}>Capture photo</button>
                  </div>
                </div>
                <div className="freshness-intro"><span className="freshness-mark">◉</span><div><strong>Check your food freshness</strong><p>Upload or capture a photo to get a visual freshness result.</p></div></div>
                <button className="button button-primary full-button" onClick={assessFreshness} disabled={!freshnessFile || Boolean(loading)}>
                  {loading === 'freshness' ? <><span className="spinner" /> Checking appearance…</> : <>Assess freshness <span>→</span></>}
                </button>
                <p className="panel-footnote">The result is a visual estimate and cannot confirm food safety.</p>
              </div>
              <div className="panel freshness-result-panel">
                {loading === 'freshness' ? (
                  <div className="freshness-loading" aria-live="polite"><div className="freshness-pulse">◉</div><strong>Examining visual condition</strong><p>Comparing visible features with the freshness model.</p></div>
                ) : freshness ? (
                  <div className="freshness-result">
                    <span className={freshness.condition.toLowerCase() === 'fresh' ? 'condition-symbol fresh' : 'condition-symbol stale'}>{freshness.condition.toLowerCase() === 'fresh' ? '✓' : '!'}</span>
                    <div><span className="mini-kicker">FOOD CONDITION ASSESSMENT</span><h3>{freshness.condition.toLowerCase() === "fresh" ? "Fresh" : "Not Fresh"}</h3><p>Model confidence: {(freshness.confidence * 100).toFixed(1)}%</p></div>
                    <div className="probability-list">
                      {Object.entries(freshness.class_probabilities).map(([label, value]) => <div className="probability-row" key={label}><span>{label}</span><div><i style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div><b>{(value * 100).toFixed(1)}%</b></div>)}
                    </div>
                    <div className="condition-explanation">
                      <strong>Why this result?</strong>
                      <p>
                        {freshness.condition_explanation ||
                          (freshness.condition.toLowerCase() === 'stale'
                            ? "The image was more similar to the model's stale examples. The model cannot identify the exact cause or when the produce became stale."
                            : "The image was more similar to the model's fresh examples. This does not establish food safety.")}
                      </p>
                    </div>
                    {freshness.heatmap_url && (
                      <div className="gradcam-evidence">
                        <span className="mini-kicker">VISUAL EVIDENCE · GRAD-CAM</span>
                        <img
                          src={freshness.heatmap_url}
                          alt="Grad-CAM heatmap overlay showing image regions influencing the freshness prediction"
                        />
                        <p>{freshness.explanation}</p>
                        <div className="gradcam-legend">
                          <span><i className="gradcam-hot" /> Higher influence</span>
                          <span><i className="gradcam-cool" /> Lower influence</span>
                        </div>
                      </div>
                    )}
                    <p className="safety-note">{freshness.safety_notice || 'Visual appearance cannot establish food safety.'}</p>
                  </div>
                ) : (
                  <div className="freshness-empty"><span className="freshness-outline">◉</span><strong>Your freshness result will appear here</strong><p>Upload a matching produce photo and run the assessment.</p></div>
                )}
              </div>
            </div>
            <p className="safety-disclaimer">Important: this is a visual estimate only. It cannot detect bacteria, toxins, or other food-safety risks. Always use proper food-safety practices.</p>
          </section>
          )}

          {activeTab === 'recipes' && (
          <section className="section-block recipe-section" id="recipes">
            <div className="section-title">
              <div>
                <span className="section-kicker"></span>
                <h2>Keep the recipe. Adapt the ingredients.</h2>
                <p>Enter any dish. AI generates its recipe, then adapts the ingredients you select.</p>
              </div>
              <span className="section-count"></span>
            </div>

            <div className="recipe-layout">
              <div className="panel recipe-form">
                <div className="form-group">
                  <label htmlFor="recipe-name">Recipe name</label>
                  <input
                    id="recipe-name"
                    type="text"
                    value={recipeName}
                    placeholder="e.g. Vegetable Biryani"
                    maxLength={120}
                    onChange={(event) => {
                      setRecipeName(event.target.value)
                      setOriginalRecipe(null)
                      setSelectedIngredients([])
                      setAdaptation(null)
                    }}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' && !loading) {
                        event.preventDefault()
                        void analyzeRecipe()
                      }
                    }}
                  />
                </div>

                <button
                  type="button"
                  className="button button-primary full-button generate-button"
                  onClick={() => void analyzeRecipe()}
                  disabled={Boolean(loading) || recipeName.trim().length < 2}
                >
                  {loading === 'recipe-analysis'
                    ? <><span className="spinner" /> Generating recipe…</>
                    : <>Generate recipe with AI <span>→</span></>}
                </button>

                {originalRecipe && (
                  <>
                    <div className="original-recipe-card">
                      <span className="mini-kicker">AI-GENERATED RECIPE</span>
                      <h3>{originalRecipe.recipe_name}</h3>
                      <div className="recipe-meta">
                        <span>{recipeModel}</span>
                        <span>{originalRecipe.ingredients.length} ingredients</span>
                      </div>
                      <h4>Select ingredients to replace</h4>
                      <p className="allergy-help">
                        Choose any ingredient you want to change.

                      </p>
                      <div className="diet-options">
                        {originalRecipe.ingredients.map((item) => (
                          <button
                            type="button"
                            key={item}
                            className={selectedIngredients.includes(item) ? 'diet-chip selected' : 'diet-chip'}
                            aria-pressed={selectedIngredients.includes(item)}
                            onClick={() => toggleIngredient(item)}
                          >
                            {selectedIngredients.includes(item) ? '✓ ' : '+ '}
                            {item}
                          </button>
                        ))}
                      </div>
                    </div>

                    <button
                      type="button"
                      className="button button-primary full-button generate-button"
                      onClick={() => void adaptRecipe()}
                      disabled={Boolean(loading) || selectedIngredients.length === 0}
                    >
                      {loading === 'recipe'
                        ? <><span className="spinner" /> Adapting recipe…</>
                        : <>Adapt selected ingredients <span>→</span></>}
                    </button>

                  </>
                )}
              </div>

              <div className="panel recipe-output">
                {loading === 'recipe-analysis' || loading === 'recipe' ? (
                  <div className="recipe-loading" aria-live="polite">
                    <div className="cooking-animation">
                      <span className="steam steam-one" />
                      <span className="steam steam-two" />
                      <span className="steam steam-three" />
                      <div>♨</div>
                    </div>
                    <span className="mini-kicker">FRESHBITE AI</span>
                    <strong>
                      {loading === 'recipe-analysis'
                        ? 'Creating your recipe'
                        : 'Adapting your recipe'}
                    </strong>
                    <p>
                      {loading === 'recipe-analysis'
                        ? 'Generating ingredients, quantities, and preparation steps.'
                        : 'Finding replacements for your selected ingredients.'}
                    </p>
                    <div className="cooking-dots"><i /><i /><i /></div>
                  </div>
                ) : adaptation ? (
                  <div className="generated-recipe">
                    <div className="recipe-result-head">
                      <span className="mini-kicker">ADAPTED RECIPE</span>
                      <span className="allergy-status">AI screening · verify labels</span>
                    </div>
                    <h3>{adaptation.adapted_recipe.recipe_name}</h3>
                    <div className="recipe-meta">
                      <span>{adaptation.model}</span>
                      <span>{adaptation.adapted_recipe.ingredients.length} ingredients</span>
                    </div>

                    <h4>Allergen information</h4>
                    <p className="allergy-help">
                      {adaptation.detected_allergens?.length
                        ? adaptation.detected_allergens.join(', ')
                        : 'The AI did not identify a specific allergen category.'}
                    </p>

                    <h4>INGREDIENT SUBSTITUTIONS</h4>
                    {adaptation.substitutions.length ? (
                      <div className="substitution-list">
                        {adaptation.substitutions.map((item, index) => (
                          <div className="substitution-item" key={`${item.original_ingredient}-${index}`}>
                            <div>
                              <span className="substitution-old">{item.original_ingredient}</span>
                              <span className="substitution-arrow">→</span>
                              <strong>{item.replacement_ingredient}</strong>
                            </div>
                            <p>{item.reason}</p>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <p className="allergy-help">
                        No direct substitution was returned. Do not use this adaptation until
                        the selected ingredient has been safely addressed.
                      </p>
                    )}

                    <div className="recipe-divider" />
                    <h4>ADAPTED INGREDIENTS</h4>
                    <ul className="recipe-ingredients">
                      {adaptation.adapted_recipe.ingredients.map((item, index) => (
                        <li key={`${index}-${item}`}><span>✓</span>{item}</li>
                      ))}
                    </ul>

                    <div className="recipe-divider" />
                    <h4>ADAPTED PREPARATION</h4>
                    <ol className="recipe-steps">
                      {adaptation.adapted_recipe.preparation_steps.map((step, index) => (
                        <li key={`${index}-${step}`}>
                          <span>{String(index + 1).padStart(2, '0')}</span>
                          <p>{step}</p>
                        </li>
                      ))}
                    </ol>
                    <p className="preservation-note">{adaptation.preservation_note}</p>
                    <p className="recipe-safety">{adaptation.safety_notice}</p>
                  </div>
                ) : originalRecipe ? (
                  <div className="generated-recipe">
                    <span className="mini-kicker">YOUR AI-GENERATED RECIPE</span>
                    <h3>{originalRecipe.recipe_name}</h3>
                    <div className="recipe-meta">
                      <span>{recipeModel}</span>
                      <span>{originalRecipe.ingredients.length} ingredients</span>
                    </div>
                    <h4>GENERATED INGREDIENTS</h4>
                    <ul className="recipe-ingredients">
                      {originalRecipe.ingredients.map((item, index) => (
                        <li key={`${index}-${item}`}><span>•</span>{item}</li>
                      ))}
                    </ul>
                    <div className="recipe-divider" />
                    <h4>PREPARATION STEPS</h4>
                    <ol className="recipe-steps">
                      {originalRecipe.preparation_steps.map((step, index) => (
                        <li key={`${index}-${step}`}>
                          <span>{String(index + 1).padStart(2, '0')}</span>
                          <p>{step}</p>
                        </li>
                      ))}
                    </ol>
                    <p className="preservation-note">
                      This recipe was generated by AI and may differ from traditional or
                      source-verified versions.
                    </p>
                  </div>
                ) : (
                  <div className="recipe-empty">
                    <div className="plate-icon">✳</div>
                    <strong>Your recipe will appear here.</strong>
                    <p>Enter a dish name and let FreshBite AI generate its ingredients and preparation.</p>
                  </div>
                )}
              </div>
            </div>
          </section>
          )}

          <footer className="footer"><a className="brand footer-brand" href="#top"><span className="brand-symbol">f</span><span>freshbite<span className="brand-ai">.ai</span></span></a><p>Eat well. Waste less. Live fresher.</p><span>AI-POWERED FOOD COMPANION</span></footer>
        </div>
      </main>
    </div>
  )
}

export default App
