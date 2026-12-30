import { Link } from 'react-router-dom'

export default function About() {
  return (
    <div className="page">
      <h1>A driver has three things to spend: tyres, battery and track position. <i>This engine works out how to spend them, lap by lap.</i></h1>
      <ol className="chain">
        <li><h2>Read</h2><p>F1 publishes every car's speed, throttle, brake and gear about four times a second. We have all 23 races of 2026, close to 27,000 laps of it.</p></li>
        <li><h2>Infer</h2><p>Battery charge is never published, but acceleration gives a car's power away. Take off what the engine gives and what drag costs, and the rest is battery. It sharpens every lap and never looks ahead. Tyre heat comes from the same physics.</p></li>
        <li><h2>Learn</h2><p>One model learned how tyres fade from five seasons, with track temperature, air temperature, humidity and wind. Another learned which fights end in a pass, from tyre age, gap, pace, battery use and circuit.</p></li>
        <li><h2>Search</h2><p>Two searches run each lap. One plays out the rest of the race hundreds of times for each possible pit stop. The other tries every mix of saving, holding and attacking over the next six laps, against the car ahead and the car behind.</p></li>
        <li><h2>Call</h2><p>One order, one reason, and the circuit marked to match: green where battery is worth using, blue where to win it back.</p></li>
      </ol>
      <p><Link to="/results">See the results</Link>, including where it fails.</p>
      <section className="split">
        <h2>Vocabulary</h2>
        <div className="body">
      <dl className="ml">
        <dt>Box</dt><dd>Come in for a pit stop.</dd>
        <dt>MJ</dt><dd>Megajoule, the unit of battery energy. A 2026 car can store 4.</dd>
        <dt>Attack lap</dt><dd>Spend about 2 MJ more than you harvest.</dd>
        <dt>Save lap</dt><dd>Harvest about 1.5 MJ more than you spend, by lifting early and charging on the straights.</dd>
        <dt>Soft, medium, hard</dt><dd>Tyre types, marked red, yellow and white. Softer grips more and usually wears sooner.</dd>
        <dt>Safety car</dt><dd>Slows everyone after an incident, which makes a pit stop cheap.</dd>
      </dl>
        </div>
      </section>
      <section className="split">
        <h2>Measured and estimated</h2>
        <div className="body">
      <ul className="plain">
        <li><b>Measured:</b> speed, throttle, brake, gear, position, lap times, tyre type and age, weather, race control.</li>
        <li><b>Estimated:</b> battery charge and power, tyre temperature. Tyre temperatures are held around 100°C for the average car, so compare cars, not the exact number. Pressure is the change since a 70°C tyre, using Pirelli's 2026 formula.</li>
        <li><b>Not known:</b> brake temperature, damage, fuel saving, and what the team says on the radio.</li>
      </ul>
      <p>Two things are taken as known before the start: the shape of the track, and the battery plan for a normal lap there. In these replays both come from the same race weekend. A plan made from only its first 12 laps changed the gain or cost of a lap by less than 0.1 seconds at the four circuits we checked.</p>
        </div>
      </section>
      <section className="split">
        <h2>Sources</h2>
        <div className="body">
      <ul className="plain">
        <li><a href="https://github.com/TracingInsights">TracingInsights</a>, 2022 to 2026: laps, tyres, overtakes and telemetry (Apache 2.0)</li>
        <li><a href="https://github.com/f1db/f1db">F1DB</a>: results and the 2027 calendar (CC BY 4.0)</li>
        <li><a href="https://commons.wikimedia.org/wiki/Category:SkySat">Satellite photos</a> of the circuits: Planet Labs, taken in 2018 (<a href="https://creativecommons.org/licenses/by-sa/4.0">CC BY-SA 4.0</a>), cropped and darkened. Singapore and Abu Dhabi have changed their layouts since, so our line leaves the old road in a few places.</li>
        <li><a href="https://commons.wikimedia.org/wiki/File:2022_Formula_One_car_at_the_2021_British_Grand_Prix_(51350002179).jpg">Car photo</a>: Jen Ross (<a href="https://creativecommons.org/licenses/by/2.0">CC BY 2.0</a>). It is the 2022 show car, cut out, with its marks removed and its red panels tinted in each team's colour.</li>
        <li><a href="https://github.com/bacinger/f1-circuits">f1-circuits</a>: outlines for circuits without usable 2026 GPS (MIT)</li>
      </ul>
      <p>The code is <a href="https://github.com/Sneh9110/F1-Race-Strategy-Intelligence-Engine">on GitHub</a>.</p>
        </div>
      </section>
    </div>
  )
}
